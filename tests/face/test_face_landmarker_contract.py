"""TST-02: one `FaceLandmarker` contract run against the fake, the cropping landmarker over a scripted fitter
and the real MediaPipe landmarker."""

from collections.abc import Iterator

import numpy as np
import pytest

from tests.face.real_models import model_file, uniform_frame
from tests.fakes import FixedFaceLandmarker, ScriptedFitter
from vultus.face.adapters.landmarks import FACE_LANDMARKER, CroppingFaceLandmarker, mediapipe_landmarker
from vultus.face.application.ports import FaceLandmarker
from vultus.face.domain import Face, FaceLandmarks
from vultus.shared.domain import BoundingBox

FRAME = uniform_frame()
FACE = Face(BoundingBox(560, 260, 720, 460), 0.95, np.zeros((5, 2), dtype=np.float32))
FIT = np.array([[0.45, 0.45], [0.55, 0.55]], dtype=np.float32)


class FaceLandmarkerContract:
    """What every landmarker promises: `None`, or finite float32 `N x 2` points (LMK-02, LMK-03)."""

    @pytest.fixture
    def landmarker(self) -> Iterator[FaceLandmarker]:
        raise NotImplementedError

    def test_the_result_is_none_or_landmarks(self, landmarker: FaceLandmarker) -> None:
        result = landmarker.landmarks(FRAME, FACE)

        assert result is None or (isinstance(result, FaceLandmarks) and result.points.shape[1] == 2)


class TestFixedFaceLandmarkerContract(FaceLandmarkerContract):
    @pytest.fixture(params=["fit", "none"])
    def landmarker(self, request: pytest.FixtureRequest) -> FaceLandmarker:  # pyright: ignore[reportIncompatibleMethodOverride] - a fixture without teardown returns
        points = FaceLandmarks(np.ones((478, 2), dtype=np.float32)) if request.param == "fit" else None
        return FixedFaceLandmarker(points)


class TestCroppingOverAScriptedFitterContract(FaceLandmarkerContract):
    @pytest.fixture
    def landmarker(self) -> Iterator[FaceLandmarker]:
        cropping = CroppingFaceLandmarker(ScriptedFitter(FIT))
        yield cropping
        cropping.close()

    def test_the_scripted_fit_lands_on_the_face(self, landmarker: FaceLandmarker) -> None:
        result = landmarker.landmarks(FRAME, FACE)

        assert result is not None
        np.testing.assert_allclose(result.points.mean(axis=0), FACE.box.center, atol=1e-3)


@pytest.mark.heavy
class TestRealMediaPipeContract(FaceLandmarkerContract):
    @pytest.fixture
    def landmarker(self) -> Iterator[FaceLandmarker]:
        real = mediapipe_landmarker(model_file(FACE_LANDMARKER))
        yield real
        real.close()

    def test_a_uniform_frame_has_no_fit(self, landmarker: FaceLandmarker) -> None:
        assert landmarker.landmarks(FRAME, FACE) is None
