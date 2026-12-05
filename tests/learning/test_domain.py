import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from vultus.learning.domain import LabelledSample
from vultus.shared.domain import Expression, InvalidValueError

sides = st.integers(min_value=1, max_value=48)
grey = st.tuples(sides, sides).flatmap(lambda hw: arrays(np.uint8, hw))
colour = st.tuples(sides, sides).flatmap(lambda hw: arrays(np.uint8, (*hw, 3)))


@given(st.one_of(grey, colour), st.sampled_from(Expression))
def test_sample_accepts_a_grey_or_colour_uint8_image(image: np.ndarray, label: Expression) -> None:
    sample = LabelledSample(image, label)
    assert sample.image is image
    assert sample.label is label


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((48, 48), dtype=np.float32),  # wrong dtype
        np.zeros((48, 48, 1), dtype=np.uint8),  # one channel in three dimensions
        np.zeros((48, 48, 4), dtype=np.uint8),  # four channels
        np.zeros(48, dtype=np.uint8),  # flat
        np.zeros((1, 48, 48, 3), dtype=np.uint8),  # batched
        np.zeros((0, 48), dtype=np.uint8),  # no rows
        np.zeros((48, 0, 3), dtype=np.uint8),  # no columns
        [[0]],  # not an array
    ],
)
def test_sample_rejects_an_image_that_is_not_uint8_h_by_w_or_h_by_w_by_three(image: np.ndarray) -> None:
    with pytest.raises(InvalidValueError):
        LabelledSample(image, Expression.NEUTRAL)
