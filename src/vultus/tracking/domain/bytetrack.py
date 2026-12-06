"""ByteTrack (FR-05, AD-006): Kalman motion, IoU and the Hungarian pairing, in two stages — high-score
detections first, then low-score ones keep the remaining tracks alive — with lifetimes counted in seconds
(NFR-02).

Reports only confirmed tracks seen this step, each with this step's detection box and score; IDs are given at
confirmation, from 1, and never reused.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from vultus.shared.domain import InvalidValueError, is_unit_interval

from .assignment import match
from .boxes import boxes_array, iou_matrix, to_xyah, to_xyxy
from .detection import Detection, Track
from .kalman import MotionState, initiate, predict, update


@dataclass(frozen=True, slots=True)
class ByteTrackConfig:
    """ByteTrack's published defaults. A detection is high when `score > high_threshold`, low when
    `low_threshold < score <= high_threshold`; a track is born from a high one with
    `score >= new_track_threshold` (`track_thresh + 0.1`); a pair matches when `IoU >= min_iou` of its stage
    (`match_thresh` 0.8 → 0.2, then 0.5, unconfirmed 0.7 → 0.3); a track is confirmed after `confirm_hits`
    consecutive hits and forgotten once unseen for more than `lost_seconds` (30 frames at 30 FPS)."""

    high_threshold: float = 0.5
    low_threshold: float = 0.1
    new_track_threshold: float = 0.6
    first_min_iou: float = 0.2
    second_min_iou: float = 0.5
    tentative_min_iou: float = 0.3
    confirm_hits: int = 2
    lost_seconds: float = 1.0

    def __post_init__(self) -> None:
        thresholds = (self.low_threshold, self.high_threshold, self.new_track_threshold)
        if not all(map(is_unit_interval, thresholds)) or not (
            self.low_threshold < self.high_threshold <= self.new_track_threshold
        ):
            msg = f"need 0 <= low < high <= new_track <= 1, got {thresholds}"
            raise InvalidValueError(msg)
        ious = (self.first_min_iou, self.second_min_iou, self.tentative_min_iou)
        if not all(math.isfinite(iou) and 0 < iou <= 1 for iou in ious):
            msg = f"every minimum IoU must be in (0, 1], got {ious}"
            raise InvalidValueError(msg)
        if self.confirm_hits < 1:
            msg = f"confirm_hits must be >= 1, got {self.confirm_hits}"
            raise InvalidValueError(msg)
        if not (math.isfinite(self.lost_seconds) and self.lost_seconds >= 0):
            msg = f"lost_seconds must be finite and >= 0, got {self.lost_seconds}"
            raise InvalidValueError(msg)


class _Phase(Enum):
    TENTATIVE = auto()
    CONFIRMED = auto()
    LOST = auto()


@dataclass(slots=True)
class _Track:
    """One followed person; its Kalman row lives in the tracker's `MotionState` at the same index."""

    phase: _Phase
    hits: int
    last_seen: float
    track_id: int | None = None


class ByteTracker:
    """`Tracker` (structurally): `update(detections, timestamp)` once per frame, timestamps non-decreasing."""

    def __init__(self, config: ByteTrackConfig | None = None) -> None:
        self._config = config or ByteTrackConfig()
        self._tracks: list[_Track] = []
        self._motion = MotionState(np.zeros((0, 8)), np.zeros((0, 8, 8)))
        self._time: float | None = None
        self._next_id = 1

    @property
    def config(self) -> ByteTrackConfig:
        return self._config

    def update(self, detections: Sequence[Detection], timestamp: float) -> tuple[Track, ...]:
        """Advance to `timestamp` with this frame's detections; the confirmed tracks seen in it, by ID."""
        first_step = self._time is None
        if not math.isfinite(timestamp) or (self._time is not None and timestamp < self._time):
            msg = f"timestamps must be finite and non-decreasing, got {timestamp} after {self._time}"
            raise InvalidValueError(msg)
        elapsed = 0.0 if self._time is None else timestamp - self._time
        self._time = timestamp
        self._keep([t for t, track in enumerate(self._tracks) if not self._expired(track, timestamp)])
        self._motion = predict(self._motion, elapsed)

        matched = self._apply(self._associate(detections), detections, timestamp)
        self._birth(detections, matched, timestamp, confirm=first_step)
        reported = [
            Track(track.track_id, detections[d].box, detections[d].score)
            for t, track in enumerate(self._tracks)
            if track.track_id is not None
            and track.phase is _Phase.CONFIRMED
            and (d := matched.get(t)) is not None
        ]
        return tuple(sorted(reported, key=lambda track: track.track_id))

    def _expired(self, track: _Track, timestamp: float) -> bool:
        """A lost track unseen for more than `lost_seconds` is forgotten before association, so it cannot
        come back (TRK-04). Only lost tracks expire: one seen on the last step survives any frame gap
        (NFR-02), and a buffer of 0 still follows a person detected on every step."""
        return track.phase is _Phase.LOST and timestamp - track.last_seen > self._config.lost_seconds

    def _associate(self, detections: Sequence[Detection]) -> dict[int, int]:
        """Track index → detection index, by ByteTrack's three stages."""
        config = self._config
        high = [d for d, detection in enumerate(detections) if detection.score > config.high_threshold]
        low = [
            d
            for d, detection in enumerate(detections)
            if config.low_threshold < detection.score <= config.high_threshold
        ]
        corners = boxes_array([detection.box for detection in detections])
        predicted = to_xyxy(self._motion.mean[:, :4])
        phases = [track.phase for track in self._tracks]
        matched: dict[int, int] = {}

        def pair(tracks: list[int], candidates: list[int], min_iou: float) -> tuple[list[int], list[int]]:
            result = match(iou_matrix(predicted[tracks], corners[candidates]), min_iou)
            matched.update((tracks[row], candidates[column]) for row, column in result.pairs)
            return [tracks[row] for row in result.unmatched_rows], [
                candidates[c] for c in result.unmatched_columns
            ]

        pool = [t for t, phase in enumerate(phases) if phase is not _Phase.TENTATIVE]
        unmatched_pool, high_left = pair(pool, high, config.first_min_iou)
        pair([t for t in unmatched_pool if phases[t] is _Phase.CONFIRMED], low, config.second_min_iou)
        pair(
            [t for t, phase in enumerate(phases) if phase is _Phase.TENTATIVE],
            high_left,
            config.tentative_min_iou,
        )
        return matched

    def _apply(
        self, matched: dict[int, int], detections: Sequence[Detection], timestamp: float
    ) -> dict[int, int]:
        """Kalman-update the matched tracks and move every track along its lifecycle; `matched` again, by the
        indices the tracks have once the dropped ones are gone."""
        rows = sorted(matched)
        if rows:
            seen = to_xyah(boxes_array([detections[matched[row]].box for row in rows]))
            updated = update(MotionState(self._motion.mean[rows], self._motion.covariance[rows]), seen)
            self._motion.mean[rows] = updated.mean
            self._motion.covariance[rows] = updated.covariance
        keep: list[int] = []
        for t, track in enumerate(self._tracks):
            if t in matched:
                track.hits += 1
                track.last_seen = timestamp
                if track.phase is _Phase.LOST or track.hits >= self._config.confirm_hits:
                    self._confirm(track)
            elif track.phase is _Phase.TENTATIVE:
                continue  # a tentative track that misses a step is dropped (BYT-07)
            else:
                track.phase = _Phase.LOST
            keep.append(t)
        self._keep(keep)
        return {index: matched[t] for index, t in enumerate(keep) if t in matched}

    def _birth(
        self, detections: Sequence[Detection], matched: dict[int, int], timestamp: float, *, confirm: bool
    ) -> None:
        """New tentative tracks from the high detections nobody took (confirmed at once on the first step)."""
        taken = set(matched.values())
        born = [
            d
            for d, detection in enumerate(detections)
            if d not in taken and detection.score >= self._config.new_track_threshold
        ]
        if not born:
            return
        for d in born:
            track = _Track(_Phase.TENTATIVE, 1, timestamp)
            if confirm or self._config.confirm_hits <= 1:
                self._confirm(track)
            self._tracks.append(track)
            matched[len(self._tracks) - 1] = d
        fresh = initiate(to_xyah(boxes_array([detections[d].box for d in born])))
        self._motion = MotionState(
            np.concatenate([self._motion.mean, fresh.mean]),
            np.concatenate([self._motion.covariance, fresh.covariance]),
        )

    def _confirm(self, track: _Track) -> None:
        track.phase = _Phase.CONFIRMED
        if track.track_id is None:
            track.track_id = self._next_id
            self._next_id += 1

    def _keep(self, indices: list[int]) -> None:
        """Drop every track (and Kalman row) not in `indices`."""
        if len(indices) == len(self._tracks):
            return
        self._tracks = [self._tracks[t] for t in indices]
        self._motion = MotionState(self._motion.mean[indices], self._motion.covariance[indices])
