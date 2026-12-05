import logging
import time
from collections.abc import Callable

import cv2

from vultus.output.adapters.annotate import FrameAnnotator, draw_fps
from vultus.output.adapters.hardware.capture_exclusion import exclude_from_capture
from vultus.output.domain import FpsMeter, SinkSignal, display_delay, fit_within, signal_for_key
from vultus.shared.domain import Frame, SceneAnalysis

logger = logging.getLogger(__name__)

_MAX_INITIAL_SIZE = (1280, 720)
_HOLD_POLL_MS = 50


class LiveWindow:
    """The annotated frames with an FPS overlay; `q`, `Esc` or closing the window asks the run to stop.

    `paced` holds each frame until its timestamp is due (video files); live sources are never paced.
    `exclude_from_capture` hides the window from screen captures (FR-02) and only warns if it cannot.
    """

    def __init__(
        self,
        *,
        title: str = "Vultus",
        exclude_from_capture: bool = False,
        paced: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._title = title
        self._exclude_from_capture = exclude_from_capture
        self._paced = paced
        self._clock = clock
        self._annotator = FrameAnnotator()
        self._meter = FpsMeter()
        self._shown = False
        self._stopped = False
        self._closed = False
        self._first_timestamp = 0.0
        self._first_shown_at = 0.0

    def show(self, frame: Frame, analysis: SceneAnalysis) -> SinkSignal:
        signal = self._show(frame, analysis)
        self._stopped = self._stopped or signal is SinkSignal.STOP
        return signal

    def hold(self) -> None:
        """Keep showing the last frame until the user quits (a still image's run has ended).

        Returns at once if the user already asked to stop, or nothing was ever shown.
        """
        if not self._shown or self._stopped or self._closed:
            return
        while self._visible() and signal_for_key(cv2.waitKey(_HOLD_POLL_MS)) is SinkSignal.CONTINUE:
            pass

    def close(self) -> None:
        if self._shown and not self._closed and self._visible():
            cv2.destroyWindow(self._title)
            cv2.waitKey(1)
        self._closed = True

    def _show(self, frame: Frame, analysis: SceneAnalysis) -> SinkSignal:
        if self._closed or (self._shown and not self._visible()):
            return SinkSignal.STOP
        canvas = self._annotator.annotate(frame, analysis)
        if not self._shown:
            self._open(frame)
        elif self._paced and self._wait_until_due(frame) is SinkSignal.STOP:
            return SinkSignal.STOP
        draw_fps(canvas, self._meter.tick(self._clock()))
        cv2.imshow(self._title, canvas)
        signal = signal_for_key(cv2.waitKey(1))
        return signal if self._visible() else SinkSignal.STOP

    def _open(self, frame: Frame) -> None:
        cv2.namedWindow(self._title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self._title, *fit_within(frame.width, frame.height, *_MAX_INITIAL_SIZE))
        if self._exclude_from_capture and (reason := exclude_from_capture(self._title)) is not None:
            logger.warning("the window stays visible to screen capture: %s", reason)
        self._shown = True
        self._first_timestamp = frame.timestamp
        self._first_shown_at = self._clock()

    def _wait_until_due(self, frame: Frame) -> SinkSignal:
        elapsed = self._clock() - self._first_shown_at
        delay_ms = round(display_delay(frame.timestamp, self._first_timestamp, elapsed) * 1000)
        return signal_for_key(cv2.waitKey(delay_ms)) if delay_ms > 0 else SinkSignal.CONTINUE

    def _visible(self) -> bool:
        return cv2.getWindowProperty(self._title, cv2.WND_PROP_VISIBLE) >= 1
