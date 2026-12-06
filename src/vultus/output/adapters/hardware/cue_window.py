"""The guided-collection window (COL-01): mirrored live preview, the expression to show, its hint, time left
and faces kept. The text and geometry come from `output.domain.cue`; this module only draws."""

import cv2
import numpy as np
from numpy.typing import NDArray

from vultus.output.domain import Cue, SinkSignal, cue_lines, fit_within, mirror_box, signal_for_key
from vultus.shared.domain import Frame

_MAX_INITIAL_SIZE = (1280, 720)
_WHITE = (255, 255, 255)
_GREEN = (80, 220, 80)
_SHADOW = (0, 0, 0)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(
    canvas: NDArray[np.uint8], text: str, origin: tuple[int, int], scale: float, colour: tuple[int, int, int]
) -> None:
    thickness = max(1, round(scale * 2))
    cv2.putText(canvas, text, origin, _FONT, scale, _SHADOW, thickness + 3, cv2.LINE_AA)
    cv2.putText(canvas, text, origin, _FONT, scale, colour, thickness, cv2.LINE_AA)


class CueWindow:
    """`q`, Esc or closing the window asks the take to stop."""

    def __init__(self, title: str = "Vultus collect") -> None:
        self._title = title
        self._shown = False
        self._closed = False

    def show(self, frame: Frame, cue: Cue) -> SinkSignal:
        if self._closed or (self._shown and not self._visible()):
            return SinkSignal.STOP
        canvas = np.ascontiguousarray(
            frame.image[:, ::-1]
        )  # mirrored preview; a copy, the frame is untouched
        unit = frame.height / 720
        if cue.face is not None:
            box = mirror_box(cue.face, frame.width)
            colour = _GREEN if cue.kept_now else _WHITE
            cv2.rectangle(
                canvas,
                (round(box.x1), round(box.y1)),
                (round(box.x2), round(box.y2)),
                colour,
                max(2, round(3 * unit)),
            )
        title, hint, status = cue_lines(cue)
        _text(
            canvas,
            title,
            (round(30 * unit), round(90 * unit)),
            2.4 * unit,
            _GREEN if cue.phase == "capture" else _WHITE,
        )
        _text(canvas, hint, (round(30 * unit), round(140 * unit)), 0.9 * unit, _WHITE)
        _text(canvas, status, (round(30 * unit), frame.height - round(40 * unit)), 0.8 * unit, _WHITE)
        bar = round(frame.width * cue.progress)
        cv2.rectangle(canvas, (0, frame.height - round(14 * unit)), (bar, frame.height), _GREEN, -1)
        if not self._shown:
            cv2.namedWindow(self._title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(self._title, *fit_within(frame.width, frame.height, *_MAX_INITIAL_SIZE))
            self._shown = True
        cv2.imshow(self._title, canvas)
        signal = signal_for_key(cv2.waitKey(1))
        return signal if self._visible() else SinkSignal.STOP

    def close(self) -> None:
        if self._shown and not self._closed and self._visible():
            cv2.destroyWindow(self._title)
            cv2.waitKey(1)
        self._closed = True

    def _visible(self) -> bool:
        return cv2.getWindowProperty(self._title, cv2.WND_PROP_VISIBLE) >= 1
