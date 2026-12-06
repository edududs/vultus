"""Where the face context's locally trained model lives: light to import (no OpenCV, no ONNX Runtime), so the
CLI can name it without loading a runtime (WIR-06)."""

from pathlib import Path

DEFAULT_EXPRESSION_MODEL = Path("expression/ferplus-cnn.onnx")
"""Where `vlts train` puts its model by default, relative to the models directory."""
TRAIN_HINT = "run: vlts train"
