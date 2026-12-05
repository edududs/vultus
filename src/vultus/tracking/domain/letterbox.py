from dataclasses import dataclass

from vultus.shared.domain import InvalidValueError


@dataclass(frozen=True, slots=True)
class Letterbox:
    """A `frame_width x frame_height` frame resized by `scale` to `width x height`, keeping its aspect ratio,
    inside a `side x side` square at the top-left corner; the rest is padding (DET-01)."""

    frame_width: int
    frame_height: int
    side: int
    scale: float
    width: int
    height: int


def letterbox_for(frame_width: int, frame_height: int, side: int) -> Letterbox:
    """How a `frame_width x frame_height` frame fits the detector's square input: the larger side fills it."""
    if min(frame_width, frame_height, side) < 1:
        msg = f"frame and model sizes must be positive, got {frame_width}x{frame_height} into {side}"
        raise InvalidValueError(msg)
    scale = min(side / frame_width, side / frame_height)
    return Letterbox(
        frame_width,
        frame_height,
        side,
        scale,
        _scaled(frame_width, scale, side),
        _scaled(frame_height, scale, side),
    )


def _scaled(length: int, scale: float, side: int) -> int:
    """`length * scale` rounded half up, as OpenMMLab's keep-ratio resize does, within `[1, side]`."""
    return min(side, max(1, int(length * scale + 0.5)))
