class VultusError(Exception):
    """Root of every error Vultus raises on purpose."""


class InvalidValueError(VultusError, ValueError):
    """A value object was built with a value that breaks one of its invariants."""


class InvalidBoundingBoxError(InvalidValueError):
    """Coordinates that do not describe a finite, non-empty box."""


class InvalidFrameError(InvalidValueError):
    """An index, timestamp or image that does not describe a frame."""


class ModelDownloadError(VultusError):
    """A pinned file could not be downloaded, or what arrived is not the pinned file."""
