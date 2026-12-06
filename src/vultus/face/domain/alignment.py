"""Eye-line alignment (CRP-02): the rotation that levels the line between the two eye keypoints, as the
inverse map OpenCV's `warpAffine(..., WARP_INVERSE_MAP)` takes from crop pixels back to image pixels."""

import math

import numpy as np
from numpy.typing import NDArray

from vultus.shared.domain import InvalidValueError

from .geometry import PixelSquare

_EYES = 2
_XY = 2


def eye_angle(keypoints: NDArray[np.float32]) -> float:
    """Radians of the line from keypoint 0 to keypoint 1 (YuNet's eyes), image axes (y down): 0 when level,
    positive when keypoint 1 is lower."""
    if keypoints.ndim != _XY or keypoints.shape[0] < _EYES or keypoints.shape[1] != _XY:
        msg = f"keypoints must be K x 2 with K >= 2, got shape {keypoints.shape}"
        raise InvalidValueError(msg)
    dx, dy = (float(v) for v in keypoints[1] - keypoints[0])
    if not (math.isfinite(dx) and math.isfinite(dy)):
        msg = "eye keypoints must be finite"
        raise InvalidValueError(msg)
    return math.atan2(dy, dx)


def alignment_map(square: PixelSquare, centre: tuple[float, float], angle: float) -> NDArray[np.float64]:
    """The 2 x 3 map from a pixel of the `square` crop to the image pixel it samples: the square laid on the
    image, turned by `angle` about `centre`, so that a line at `angle` through `centre` comes out level.
    `angle = 0` is the plain whole-pixel translation `replicate_crop` takes."""
    cos, sin = math.cos(angle), math.sin(angle)
    cx, cy = centre
    ox, oy = square.x - cx, square.y - cy
    return np.array(
        [[cos, -sin, cos * ox - sin * oy + cx], [sin, cos, sin * ox + cos * oy + cy]], dtype=np.float64
    )
