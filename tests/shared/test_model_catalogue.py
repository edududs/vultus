"""MOD-05, MOD-10: selecting models by name from a catalogue with unique names."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import InvalidValueError, ModelAsset, ModelCatalogue, UnknownModelError


def asset(name: str) -> ModelAsset:
    return ModelAsset(name, f"https://example.org/{name}.onnx", "a" * 64, f"{name}.onnx", "MIT")


CATALOGUE = ModelCatalogue((asset("person"), asset("face"), asset("landmarks")))


def test_two_assets_with_one_name_are_refused() -> None:
    with pytest.raises(InvalidValueError, match="unique"):
        ModelCatalogue((asset("face"), asset("person"), asset("face")))


def test_no_name_selects_every_asset_in_catalogue_order() -> None:
    assert [a.name for a in CATALOGUE.select([])] == ["person", "face", "landmarks"]


@given(st.lists(st.sampled_from(["person", "face", "landmarks"]), min_size=1))
def test_names_select_their_assets_once_in_the_order_first_named(names: list[str]) -> None:
    assert [a.name for a in CATALOGUE.select(names)] == list(dict.fromkeys(names))


def test_an_unknown_name_is_named_with_every_known_one() -> None:
    with pytest.raises(UnknownModelError) as caught:
        CATALOGUE.select(["face", "nope"])

    message = str(caught.value)
    assert "nope" in message
    assert all(name in message for name in ("person", "face", "landmarks"))
