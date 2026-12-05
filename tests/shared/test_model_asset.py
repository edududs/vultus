from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import InvalidValueError, ModelAsset

_SHA = "a" * 64


def _asset(**overrides: str) -> ModelAsset:
    fields = {
        "name": "yunet",
        "url": "https://example.org/yunet.onnx",
        "sha256": _SHA,
        "filename": "yunet.onnx",
        "license": "MIT",
    }
    fields.update(overrides)
    return ModelAsset(**fields)


def test_valid_asset_lands_under_its_name() -> None:
    assert _asset().path_in(Path("models")) == Path("models") / "yunet" / "yunet.onnx"


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "YuNet"},
        {"name": "-yunet"},
        {"name": ""},
        {"url": "http://example.org/yunet.onnx"},
        {"sha256": "A" * 64},
        {"sha256": "a" * 63},
        {"filename": "../yunet.onnx"},
        {"filename": "sub/yunet.onnx"},
        {"filename": "a..onnx"},
        {"license": "  "},
    ],
)
def test_invalid_fields_are_rejected(overrides: dict[str, str]) -> None:
    with pytest.raises(InvalidValueError):
        _asset(**overrides)


@given(st.text(alphabet="0123456789abcdef", min_size=64, max_size=64))
def test_any_lowercase_hex_digest_is_accepted(digest: str) -> None:
    assert _asset(sha256=digest).sha256 == digest
