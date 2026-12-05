import cv2
import numpy as np
from numpy.typing import NDArray

from vultus.output.domain import Colour, expression_label, fps_label, person_label, track_colour
from vultus.shared.domain import BoundingBox, Frame, SceneAnalysis

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.5
_TEXT_THICKNESS = 1
_BOX_THICKNESS = 2
_TEXT_GAP = 4
_FPS_ORIGIN = (8, 20)
_WHITE: Colour = (255, 255, 255)
_BLACK: Colour = (0, 0, 0)


class FrameAnnotator:
    """Draws a frame's `SceneAnalysis` on a canvas it reuses from frame to frame (NFR-03).

    The frame's own image is never drawn on (AD-012). A returned canvas is valid until the next call.
    """

    def __init__(self) -> None:
        self._canvas: NDArray[np.uint8] | None = None

    def annotate(self, frame: Frame, analysis: SceneAnalysis) -> NDArray[np.uint8]:
        if self._canvas is None or self._canvas.shape != frame.image.shape:
            self._canvas = np.empty_like(frame.image)
        canvas = self._canvas
        np.copyto(canvas, frame.image)
        for person in analysis.people:
            colour = track_colour(person.track_id)
            _draw_box(canvas, person.box, colour, person_label(person))
            if person.face is not None:
                reading = person.face.expression
                label = None if reading is None else expression_label(reading)
                _draw_box(canvas, person.face.box, colour, label)
                if person.face.landmarks is not None:
                    _draw_points(canvas, person.face.landmarks, colour)
        return canvas


def draw_fps(canvas: NDArray[np.uint8], fps: float | None) -> None:
    """The FPS overlay, top-left, white on a black outline so it reads on any background."""
    text = fps_label(fps)
    cv2.putText(canvas, text, _FPS_ORIGIN, _FONT, _FONT_SCALE, _BLACK, _TEXT_THICKNESS + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, _FPS_ORIGIN, _FONT, _FONT_SCALE, _WHITE, _TEXT_THICKNESS, cv2.LINE_AA)


def _draw_box(canvas: NDArray[np.uint8], box: BoundingBox, colour: Colour, label: str | None) -> None:
    top_left = (round(box.x1), round(box.y1))
    cv2.rectangle(canvas, top_left, (round(box.x2), round(box.y2)), colour, _BOX_THICKNESS)
    if label is not None:
        (_, text_height), _ = cv2.getTextSize(label, _FONT, _FONT_SCALE, _TEXT_THICKNESS)
        baseline_y = max(text_height, top_left[1] - _TEXT_GAP)
        cv2.putText(canvas, label, (top_left[0], baseline_y), _FONT, _FONT_SCALE, colour, _TEXT_THICKNESS)


def _draw_points(canvas: NDArray[np.uint8], points: NDArray[np.float32], colour: Colour) -> None:
    """One pixel per point at `(round(x), round(y))`; points off the canvas are skipped (SCN-03).

    Vectorised: 478 points per face would cost a draw call each.
    """
    height, width = canvas.shape[:2]
    pixels = np.rint(points)
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    xs, ys = pixels[inside].astype(np.intp).T
    canvas[ys, xs] = colour
