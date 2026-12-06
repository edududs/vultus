"""AD-010: one `PersonDetector` contract (DET-02..05) run against the fake and the YOLOX adapter."""

from pathlib import Path

import numpy as np
import pytest

from tests.face.real_models import MODELS_DIR, model_file
from tests.fakes import ScriptedPersonDetector
from tests.golden import golden_frame
from tests.onnx_models import end2end_detector, install
from vultus.shared.adapters.onnx_runtime import CPU_ONLY
from vultus.shared.domain import BoundingBox, Frame
from vultus.tracking.adapters.models import PERSON_DETECTOR
from vultus.tracking.adapters.yolox import open_person_detector
from vultus.tracking.application.ports import PersonDetector
from vultus.tracking.domain import Detection

SIZES = ((160, 120), (1280, 720), (720, 1280), (416, 416))
# rows in the synthetic model's 416 x 416 input: inside, crossing the frame edge, under the threshold
SCRIPTED = np.array(
    [[10, 10, 100, 120, 0.7], [300, 50, 900, 900, 0.95], [5, 5, 50, 50, 0.2]],
    dtype=np.float32,
)


def frames() -> list[Frame]:
    return [Frame(i, i / 30, golden_frame(i, width, height)) for i, (width, height) in enumerate(SIZES)]


class PersonDetectorContract:
    @pytest.fixture
    def detector(self, tmp_path: Path) -> PersonDetector:
        raise NotImplementedError

    def test_boxes_lie_in_the_frame_with_unit_scores_highest_first(self, detector: PersonDetector) -> None:
        for frame in frames():
            found = detector.detect(frame)

            for detection in found:
                assert 0 <= detection.box.x1 < detection.box.x2 <= frame.width
                assert 0 <= detection.box.y1 < detection.box.y2 <= frame.height
                assert 0.0 <= detection.score <= 1.0
            assert [d.score for d in found] == sorted((d.score for d in found), reverse=True)

    def test_the_frame_is_never_modified(self, detector: PersonDetector) -> None:
        for frame in frames():
            before = frame.image.copy()

            detector.detect(frame)

            np.testing.assert_array_equal(frame.image, before)


class TestScriptedPersonDetectorContract(PersonDetectorContract):
    @pytest.fixture
    def detector(self, tmp_path: Path) -> PersonDetector:
        del tmp_path
        box = BoundingBox(10, 10, 100, 110)
        return ScriptedPersonDetector(
            {i: [Detection(box, 0.9), Detection(box, 0.4)] for i in range(len(SIZES))}
        )


class TestYoloxOnASyntheticModelContract(PersonDetectorContract):
    @pytest.fixture
    def detector(self, tmp_path: Path) -> PersonDetector:
        model = end2end_detector(416, SCRIPTED, np.zeros(3, np.int64))
        return open_person_detector(tmp_path, CPU_ONLY, asset=install(PERSON_DETECTOR, tmp_path, model))


@pytest.mark.heavy
class TestYoloxOnThePulledModelContract(PersonDetectorContract):
    """Needs `vlts models pull person-yolox-tiny` (`VLTS_MODELS_DIR`, else models/)."""

    @pytest.fixture
    def detector(self, tmp_path: Path) -> PersonDetector:
        del tmp_path
        model_file(PERSON_DETECTOR)  # skips with the pull hint when it is not pulled
        return open_person_detector(MODELS_DIR)
