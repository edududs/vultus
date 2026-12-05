"""What the annotations say and in which colour: everything about drawing that is not pixels."""

from vultus.shared.domain import ExpressionReading, PersonObservation

type Colour = tuple[int, int, int]
"""Blue, green, red: OpenCV's channel order."""

PALETTE: tuple[Colour, ...] = (
    (255, 128, 0),  # azure
    (0, 200, 255),  # amber
    (80, 220, 100),  # green
    (200, 80, 255),  # pink
    (255, 255, 0),  # cyan
    (0, 100, 255),  # orange
    (255, 0, 160),  # violet
    (160, 255, 200),  # mint
)
"""One colour per track id, cycling: a person keeps their colour while they keep their id."""


def person_label(person: PersonObservation) -> str:
    return f"#{person.track_id}"


def expression_label(reading: ExpressionReading) -> str:
    return f"{reading.expression.value} {round(reading.confidence * 100)}%"


def track_colour(track_id: int) -> Colour:
    return PALETTE[(track_id - 1) % len(PALETTE)]


def fps_label(fps: float | None) -> str:
    """The FPS overlay: one decimal, or `--` before there is a rate."""
    return "FPS --" if fps is None else f"FPS {fps:.1f}"
