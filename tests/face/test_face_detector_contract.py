"""TST-01: one `FaceDetector` contract run against the fake, YuNet over a scripted net and the real YuNet."""

from collections.abc import Sequence

import numpy as np
import pytest

from tests.face.real_models import model_file, uniform_frame
from tests.fakes import ScriptedFaceDetector, ScriptedYuNetNet
from vultus.face.adapters.yunet import YUNET, YuNetFaceDetector
from vultus.face.application.ports import FaceDetector
from vultus.face.domain import Face
from vultus.shared.domain import BoundingBox, Frame

FRAME = uniform_frame()
INSIDE = Face(BoundingBox(600, 200, 680, 300), 0.97, np.zeros((5, 2), dtype=np.float32))
SPILLING_ROWS = np.array(
    [
        [600, 100, 50, 60, *([610, 120] * 5), 0.95],  # inside the 640 x 360 detector image
        [-30, 330, 80, 80, *([0, 340] * 5), 0.92],  # past the bottom-left corner
        [620, -10, 40, 40, *([630, 0] * 5), 0.91],  # past the top-right corner
    ],
    dtype=np.float32,
)


class FaceDetectorContract:
    """What every face detector promises (FDT-01, FDT-03)."""

    @pytest.fixture
    def detector(self) -> FaceDetector:
        raise NotImplementedError

    def faces(self, detector: FaceDetector) -> Sequence[Face]:
        return detector.detect(FRAME)

    def test_every_face_lies_inside_the_frame(self, detector: FaceDetector) -> None:
        for face in self.faces(detector):
            assert 0 <= face.box.x1 < face.box.x2 <= FRAME.width
            assert 0 <= face.box.y1 < face.box.y2 <= FRAME.height
            assert 0 <= face.score <= 1
            assert face.keypoints.shape == (5, 2)


class TestScriptedFaceDetectorContract(FaceDetectorContract):
    @pytest.fixture
    def detector(self) -> FaceDetector:
        return ScriptedFaceDetector({FRAME.index: [INSIDE]})

    def test_it_returns_the_script(self, detector: FaceDetector) -> None:
        assert list(self.faces(detector)) == [INSIDE]


class TestYuNetOverAScriptedNetContract(FaceDetectorContract):
    @pytest.fixture
    def detector(self) -> FaceDetector:
        return YuNetFaceDetector(ScriptedYuNetNet(SPILLING_ROWS))

    def test_every_scripted_row_becomes_a_face(self, detector: FaceDetector) -> None:
        assert len(self.faces(detector)) == len(SPILLING_ROWS)


@pytest.mark.heavy
class TestRealYuNetContract(FaceDetectorContract):
    @pytest.fixture
    def detector(self) -> FaceDetector:
        return YuNetFaceDetector.from_model(model_file(YUNET))

    def test_a_uniform_frame_has_no_face(self, detector: FaceDetector) -> None:
        assert list(self.faces(detector)) == []

    def test_noise_gives_only_faces_inside_the_frame(self, detector: FaceDetector) -> None:
        noise = np.random.default_rng(7).integers(0, 256, (FRAME.height, FRAME.width, 3), dtype=np.uint8)
        for face in detector.detect(Frame(0, 0.0, noise)):
            assert 0 <= face.box.x1 < face.box.x2 <= FRAME.width
            assert 0 <= face.box.y1 < face.box.y2 <= FRAME.height
