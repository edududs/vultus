from vultus.shared.domain import VultusError


class RecordingError(VultusError):
    """The annotated video could not be written."""


class EventsError(VultusError):
    """The event timeline could not be written."""
