"""TST-01 for `ExpressionClassifier`: one contract run against the fake and the ONNX adapter (shade model on
the fast gate; the real trained model in `test_expression_heavy.py`)."""

from pathlib import Path

import pytest

from tests.face.expression_models import face_at, painted_frame, write_expression_model
from tests.fakes import ConstantExpressionClassifier
from vultus.face.adapters.expression import open_expression_classifier
from vultus.face.application.ports import ExpressionClassifier
from vultus.face.domain import ExpressionPrediction
from vultus.shared.adapters.onnx_runtime import CPU_ONLY
from vultus.shared.domain import Expression

FACES = [face_at(20, 20, 60, 70), face_at(200, 100, 240, 140), face_at(0, 200, 30, 240)]
FRAME = painted_frame(
    [(FACES[0], Expression.SAD), (FACES[1], Expression.NEUTRAL), (FACES[2], Expression.FEAR)]
)


class ExpressionClassifierContract:
    """What every expression classifier promises (port docstring, XPR-01)."""

    @pytest.fixture
    def classifier(self) -> ExpressionClassifier:
        raise NotImplementedError

    def test_one_valid_prediction_per_face(self, classifier: ExpressionClassifier) -> None:
        predictions = classifier.classify(FRAME, FACES)

        assert len(predictions) == len(FACES)
        assert all(isinstance(prediction, ExpressionPrediction) for prediction in predictions)

    def test_the_order_of_faces_is_kept(self, classifier: ExpressionClassifier) -> None:
        forward = [p.top for p in classifier.classify(FRAME, FACES)]
        backward = [p.top for p in classifier.classify(FRAME, FACES[::-1])]

        assert backward == forward[::-1]

    def test_no_faces_no_predictions(self, classifier: ExpressionClassifier) -> None:
        assert list(classifier.classify(FRAME, [])) == []


class TestConstantExpressionClassifierContract(ExpressionClassifierContract):
    @pytest.fixture
    def classifier(self) -> ExpressionClassifier:
        return ConstantExpressionClassifier(Expression.HAPPY)


class TestOnnxExpressionClassifierContract(ExpressionClassifierContract):
    @pytest.fixture
    def classifier(self, tmp_path: Path) -> ExpressionClassifier:
        return open_expression_classifier(write_expression_model(tmp_path), CPU_ONLY)

    def test_each_face_reads_as_its_shade(self, classifier: ExpressionClassifier) -> None:
        tops = [prediction.top for prediction in classifier.classify(FRAME, FACES)]

        assert tops == [Expression.SAD, Expression.NEUTRAL, Expression.FEAR]
