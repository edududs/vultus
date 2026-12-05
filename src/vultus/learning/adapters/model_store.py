import json
from pathlib import Path

from vultus.learning.domain import ExpressionModelCard
from vultus.shared.adapters.files import sha256_of

DEFAULT_ROOT = Path("models/expression")


class FileModelStore:
    """`<root>/<name>.onnx` with its card `<root>/<name>.json` beside it (git-ignored, AD-002)."""

    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        self._root = root

    def model_path(self, name: str) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        return self._root / f"{name}.onnx"

    def digest(self, path: Path) -> str:
        return sha256_of(path)

    def save_card(self, card: ExpressionModelCard) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        path = self._root / f"{card.name}.json"
        path.write_text(json.dumps(card.to_json_dict(), indent=2) + "\n", encoding="utf-8")
        return path


def read_card(path: Path) -> ExpressionModelCard:
    """The card stored at `path` (what M6 loads beside the model)."""
    data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return ExpressionModelCard.from_json_dict(data)
