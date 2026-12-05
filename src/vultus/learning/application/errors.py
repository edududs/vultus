from vultus.shared.domain import VultusError


class DatasetError(VultusError):
    """A dataset on disk cannot be read as labelled expressions: wrong layout, bad file, bad download."""


class EmptyDatasetError(VultusError):
    """A use case was given a dataset without a single sample."""
