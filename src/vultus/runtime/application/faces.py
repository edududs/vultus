"""The face stage: each person's face and, optionally, its landmarks (SCN-02) and expression (WIR-01)."""

from collections.abc import Callable
from dataclasses import replace

from vultus.face.application.ports import FaceDetector, FaceLandmarker
from vultus.face.domain import Face, associate
from vultus.shared.domain import ExpressionReading, FaceObservation, Frame, PersonObservation, SceneAnalysis

from .expressions import ExpressionReader


class FaceStage:
    """Finds the faces in a frame once, gives each to at most one person and fits landmarks to, and reads the
    expression of, those faces only. Faces nobody got are dropped and counted in `dropped_faces`, a running
    total."""

    def __init__(
        self,
        detector: FaceDetector,
        landmarker: FaceLandmarker | None,
        reader: ExpressionReader | None = None,
    ) -> None:
        self._detector = detector
        self._landmarker = landmarker
        self._reader = reader
        self._dropped = 0

    @property
    def dropped_faces(self) -> int:
        return self._dropped

    def attach(self, frame: Frame, people: tuple[PersonObservation, ...]) -> tuple[PersonObservation, ...]:
        """The same people, in the same order, each with the face this frame shows for them (or none)."""
        faces = list(self._detector.detect(frame))
        assignment = associate([person.box for person in people], [face.box for face in faces])
        self._dropped += assignment.dropped
        assigned = [
            (person.track_id, faces[index])
            for person, index in zip(people, assignment.faces, strict=True)
            if index is not None
        ]
        readings: dict[int, ExpressionReading] = {}
        if self._reader is not None:
            readings = self._reader.read(frame, assigned, {person.track_id for person in people})
        return tuple(
            replace(
                person,
                face=None
                if index is None
                else self._observe(frame, faces[index], readings.get(person.track_id)),
            )
            for person, index in zip(people, assignment.faces, strict=True)
        )

    def _observe(self, frame: Frame, face: Face, reading: ExpressionReading | None) -> FaceObservation:
        fitted = None if self._landmarker is None else self._landmarker.landmarks(frame, face)
        return FaceObservation(face.box, reading, None if fitted is None else fitted.points)


def with_faces(
    analyze: Callable[[Frame], SceneAnalysis], stage: FaceStage | None
) -> Callable[[Frame], SceneAnalysis]:
    """`analyze`, then the face stage over the people it found (RUN-01); `analyze` itself without a stage."""
    if stage is None:
        return analyze

    def analyze_with_faces(frame: Frame) -> SceneAnalysis:
        scene = analyze(frame)
        return replace(scene, people=stage.attach(frame, scene.people))

    return analyze_with_faces
