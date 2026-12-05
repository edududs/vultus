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


class UnknownModelError(VultusError):
    """A model name that is not in the catalogue."""


class MissingModelError(VultusError):
    """A model the stage needs is not on disk. Callers warn and skip the stage (project-wide policy)."""


class CorruptModelError(VultusError):
    """A model is on disk but is not the pinned file (or cannot be loaded). Callers stop with exit 1."""
