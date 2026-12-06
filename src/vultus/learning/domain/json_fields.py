"""Reading untyped JSON objects at a boundary: each accessor names the field it refuses (AD-004)."""

import math
from typing import TYPE_CHECKING, cast

from vultus.shared.domain import InvalidValueError

if TYPE_CHECKING:
    from collections.abc import Mapping


def _refuse(message: str) -> InvalidValueError:
    return InvalidValueError(message)


class JsonFields:
    """Typed access to one JSON object; `label` prefixes every error (e.g. `take field plan`)."""

    def __init__(self, data: object, label: str) -> None:
        if not isinstance(data, dict):
            msg = f"{label} must be an object"
            raise _refuse(msg)
        self._data = cast("Mapping[str, object]", data)
        self._label = label

    def value(self, key: str) -> object:
        if key not in self._data:
            msg = f"{self._label}.{key} is missing"
            raise _refuse(msg)
        return self._data[key]

    def keys(self) -> tuple[str, ...]:
        return tuple(self._data)

    def section(self, key: str) -> "JsonFields":
        return JsonFields(self.value(key), f"{self._label}.{key}")

    def text(self, key: str) -> str:
        value = self.value(key)
        if not isinstance(value, str):
            msg = f"{self._label}.{key} must be a string"
            raise _refuse(msg)
        return value

    def optional_text(self, key: str) -> str | None:
        return None if self.value(key) is None else self.text(key)

    def integer(self, key: str) -> int:
        return _integer(self.value(key), f"{self._label}.{key}")

    def optional_integer(self, key: str) -> int | None:
        return None if self.value(key) is None else self.integer(key)

    def number(self, key: str) -> float:
        return _number(self.value(key), f"{self._label}.{key}")

    def items(self, key: str) -> list[object]:
        value = self.value(key)
        if not isinstance(value, list):
            msg = f"{self._label}.{key} must be a list"
            raise _refuse(msg)
        return cast("list[object]", value)

    def texts(self, key: str) -> tuple[str, ...]:
        values = self.items(key)
        if not all(isinstance(value, str) for value in values):
            msg = f"{self._label}.{key} must be a list of strings"
            raise _refuse(msg)
        return tuple(cast("list[str]", values))

    def integers(self, key: str, length: int) -> tuple[int, ...]:
        values = self.items(key)
        if len(values) != length:
            msg = f"{self._label}.{key} must hold {length} integers"
            raise _refuse(msg)
        return tuple(_integer(value, f"{self._label}.{key}") for value in values)

    def numbers(self, key: str, length: int) -> tuple[float, ...]:
        values = self.items(key)
        if len(values) != length:
            msg = f"{self._label}.{key} must hold {length} numbers"
            raise _refuse(msg)
        return tuple(_number(value, f"{self._label}.{key}") for value in values)


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"{name} must be an integer"
        raise _refuse(msg)
    return value


def _number(value: object, name: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        msg = f"{name} must be a finite number"
        raise _refuse(msg)
    return float(value)
