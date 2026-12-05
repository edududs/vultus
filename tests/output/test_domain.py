from vultus.output.domain import SinkSignal


def test_a_sink_either_lets_the_run_continue_or_asks_it_to_stop() -> None:
    assert {signal.name for signal in SinkSignal} == {"CONTINUE", "STOP"}
