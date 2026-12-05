from vultus.shared.domain import InvalidValueError


def fit_within(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    """`width x height` scaled down, keeping its aspect ratio, to fit the box; never scaled up."""
    if min(width, height, max_width, max_height) < 1:
        msg = f"sizes must be >= 1, got {width}x{height} within {max_width}x{max_height}"
        raise InvalidValueError(msg)
    scale = min(1.0, max_width / width, max_height / height)
    return max(1, round(width * scale)), max(1, round(height * scale))
