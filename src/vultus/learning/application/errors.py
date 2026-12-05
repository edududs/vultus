from vultus.shared.domain import VultusError


class DatasetError(VultusError):
    """A dataset on disk cannot be read as labelled expressions: wrong layout, bad file, bad download."""


class EmptyDatasetError(VultusError):
    """A use case was given a dataset without a single sample."""


class ExportMismatchError(VultusError):
    """The exported model does not reproduce the trained model's predictions (EXP-02)."""


class ModelLoadError(VultusError):
    """A file that should hold an exported expression model cannot be loaded."""


class DeviceUnavailableError(VultusError):
    """The compute device asked for is not there (e.g. `--device cuda` without CUDA)."""
