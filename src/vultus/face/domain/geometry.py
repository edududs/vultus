"""Pixel geometry of the face stage: detection input size (FDT-02)."""

DETECTION_MAX_SIDE = 640
"""YuNet sees frames scaled down to this longer side: 3x faster than 720p, faces of ~17 px still found."""


def detection_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """`(width, height)` scaled down so the longer side is `max_side`; unchanged when it already fits."""
    longer = max(width, height)
    if longer <= max_side:
        return width, height
    scale = max_side / longer
    return max(1, round(width * scale)), max(1, round(height * scale))
