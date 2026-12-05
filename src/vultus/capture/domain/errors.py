from vultus.shared.domain import VultusError


class SourceUnavailableError(VultusError):
    """A frame source could not be opened: a missing device, an unreadable file, an unknown monitor."""
