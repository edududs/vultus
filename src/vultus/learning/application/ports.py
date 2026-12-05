from typing import Protocol

from vultus.learning.domain import LabelledSample
from vultus.shared.domain import Expression


class LabelledDataset(Protocol):
    """A finite, indexable set of labelled images."""

    def __len__(self) -> int:
        """How many samples the dataset holds."""
        ...

    def __getitem__(self, index: int) -> LabelledSample:
        """The sample at `index`, for `0 <= index < len(self)`; `IndexError` otherwise."""
        ...

    @property
    def classes(self) -> tuple[Expression, ...]:
        """The expressions this dataset's labels are drawn from, in `Expression` order (AD-012)."""
        ...
