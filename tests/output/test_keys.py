"""OUT-02: q, Q and Esc stop the run; no key or any other key continues."""

import pytest

from vultus.output.domain import SinkSignal, signal_for_key


@pytest.mark.parametrize("key", [ord("q"), ord("Q"), 27, 0x100 | ord("q"), 0x10000 | 27])
def test_stop_keys_stop(key: int) -> None:
    assert signal_for_key(key) is SinkSignal.STOP


@pytest.mark.parametrize("key", [-1, ord("w"), ord(" "), 13, 0x100 | ord("w"), 255])
def test_other_keys_continue(key: int) -> None:
    assert signal_for_key(key) is SinkSignal.CONTINUE
