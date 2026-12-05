"""CAP-03: video timestamps follow the nominal frame rate, 30 FPS when it is unusable."""

import math

from hypothesis import given
from hypothesis import strategies as st

from vultus.capture.domain import DEFAULT_VIDEO_FPS, video_timestamp

indices = st.integers(min_value=0, max_value=10**6)


@given(indices, st.floats(min_value=1.0, max_value=1_000.0))
def test_timestamp_is_index_over_nominal_fps(index: int, fps: float) -> None:
    assert video_timestamp(index, fps) == index / fps


@given(indices, st.sampled_from([0.0, -0.0, -25.0, math.nan, math.inf, -math.inf]))
def test_unusable_fps_falls_back_to_30(index: int, fps: float) -> None:
    assert DEFAULT_VIDEO_FPS == 30.0
    assert video_timestamp(index, fps) == index / 30.0
