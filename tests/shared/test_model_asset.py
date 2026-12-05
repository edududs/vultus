from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vultus.shared.domain import InvalidValueError, ModelAsset, pull_hint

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


_SEGMENT = st.from_regex(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,15}", fullmatch=True)


@given(st.lists(_SEGMENT, min_size=1, max_size=4))
def test_any_relative_archive_member_is_accepted(segments: list[str]) -> None:
    member = "/".join(segments)
    assert _asset(archive_member=member).archive_member == member


@pytest.mark.parametrize(
    "member",
    ["", "/abs/model.onnx", "../model.onnx", "a/../model.onnx", "a/./model.onnx", r"a\model.onnx",
     "C:/model.onnx", "a//model.onnx", "a/"],
)  # fmt: skip
def test_unsafe_archive_members_are_rejected(member: str) -> None:
    with pytest.raises(InvalidValueError):
        _asset(archive_member=member)


def test_an_asset_without_archive_member_is_a_plain_file() -> None:
    assert _asset().archive_member is None


def test_the_pull_hint_names_the_command_and_the_model() -> None:
    assert pull_hint("yunet") == "run: vlts models pull yunet"
