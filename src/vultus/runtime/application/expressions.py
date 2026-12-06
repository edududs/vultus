"""The expression part of the face stage: one classification per frame, smoothed per track (WIR-01)."""

from collections.abc import Collection, Sequence

from vultus.face.application.ports import ExpressionClassifier
from vultus.face.domain import ExpressionSmoother, Face
from vultus.runtime.domain import ClassifierContractError
from vultus.shared.domain import ExpressionReading, Frame


class ExpressionReader:
    """Reads the faces given to people in one `classify` call and steadies each track's reading over time."""

    def __init__(self, classifier: ExpressionClassifier, smoother: ExpressionSmoother) -> None:
        self._classifier = classifier
        self._smoother = smoother

    def read(
        self, frame: Frame, faces: Sequence[tuple[int, Face]], present: Collection[int]
    ) -> dict[int, ExpressionReading]:
        """The smoothed reading of each `(track_id, face)`, keyed by track id. `present` is every track in the
        frame: tracks no longer in it are forgotten even when no face was seen (SMO-05)."""
        predictions = self._classifier.classify(frame, [face for _, face in faces]) if faces else ()
        if len(predictions) != len(faces):
            msg = f"the expression classifier returned {len(predictions)} predictions for {len(faces)} faces"
            raise ClassifierContractError(msg)
        by_track = {
            track_id: prediction for (track_id, _), prediction in zip(faces, predictions, strict=True)
        }
        smoothed = self._smoother.update(frame.timestamp, by_track, present)
        return {track_id: prediction.reading() for track_id, prediction in smoothed.items()}
