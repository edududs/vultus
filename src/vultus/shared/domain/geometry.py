import math
from dataclasses import dataclass

from .errors import InvalidBoundingBoxError, InvalidValueError


def _positive_finite_area(x1: float, y1: float, x2: float, y2: float) -> bool:
    """True when the corners span a box whose area is a finite float above zero.

    Strictly ordered corners can still overflow (`inf`) or underflow (`0.0`) once multiplied.
    """
    area = (x2 - x1) * (y2 - y1)
    return x1 < x2 and y1 < y2 and math.isfinite(area) and area > 0


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned box in pixel coordinates, origin top-left, `x1 < x2` and `y1 < y2`."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        corners = (self.x1, self.y1, self.x2, self.y2)
        if not all(math.isfinite(value) for value in corners) or not _positive_finite_area(*corners):
            msg = f"not a finite, non-empty box: {corners}"
            raise InvalidBoundingBoxError(msg)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def iou(self, other: "BoundingBox") -> float:
        """Intersection over union, in `[0, 1]`; `0.0` when the boxes only touch or do not meet."""
        inter_width = min(self.x2, other.x2) - max(self.x1, other.x1)
        inter_height = min(self.y2, other.y2) - max(self.y1, other.y1)
        if inter_width <= 0 or inter_height <= 0:
            return 0.0
        intersection = inter_width * inter_height
        return min(1.0, intersection / (self.area + other.area - intersection))

    def clip(self, width: float, height: float) -> "BoundingBox | None":
        """The part of the box inside `[0, width] x [0, height]`, or `None` when nothing is left."""
        if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
            msg = f"frame size must be finite and positive, got {width} x {height}"
            raise InvalidValueError(msg)
        corners = (max(self.x1, 0.0), max(self.y1, 0.0), min(self.x2, width), min(self.y2, height))
        return BoundingBox(*corners) if _positive_finite_area(*corners) else None
