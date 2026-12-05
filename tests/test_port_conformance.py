"""PRT-02: each fake is assigned to a variable annotated with its port, so pyright strict proves it
implements the port. The runtime checks hold the fakes to the contracts their ports document."""

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.fakes import (
    ConstantExpressionClassifier,
    FixedFaceLandmarker,
    InMemoryLabelledDataset,
    ListFrameSource,
    RecordingEventSink,
    RecordingFrameSink,
    ScriptedFaceDetector,
    ScriptedPersonDetector,
    SequentialPipelineRunner,
    SequentialTracker,
)
from vultus.face.domain import Face
from vultus.learning.domain import LabelledSample
from vultus.shared.domain import BoundingBox, Expression, Frame

if TYPE_CHECKING:
    from vultus.capture.application.ports import FrameSource
    from vultus.face.application.ports import ExpressionClassifier, FaceDetector, FaceLandmarker
    from vultus.learning.application.ports import LabelledDataset
    from vultus.output.application.ports import EventSink, FrameSink
    from vultus.runtime.application.ports import PipelineRunner
    from vultus.tracking.application.ports import PersonDetector, Tracker


def frame(index: int) -> Frame:
    return Frame(index, index / 30, np.zeros((4, 4, 3), dtype=np.uint8))


def face() -> Face:
    return Face(BoundingBox(0, 0, 2, 2), 0.9, np.zeros((5, 2), dtype=np.float32))


def test_every_port_has_a_fake_that_implements_it() -> None:
    fakes: tuple[
        FrameSource,
        FrameSink,
        EventSink,
        PersonDetector,
        Tracker,
        FaceDetector,
        FaceLandmarker,
        ExpressionClassifier,
        LabelledDataset,
        PipelineRunner,
    ] = (
        ListFrameSource([]),
        RecordingFrameSink(),
        RecordingEventSink(),
        ScriptedPersonDetector({}),
        SequentialTracker(),
        ScriptedFaceDetector({}),
        FixedFaceLandmarker(None),
        ConstantExpressionClassifier(Expression.NEUTRAL),
        InMemoryLabelledDataset([]),
        SequentialPipelineRunner(),
    )
    assert len(fakes) == 10


def test_frame_source_returns_none_for_good_once_exhausted() -> None:
    source: FrameSource = ListFrameSource([frame(0)])

    assert source.read() is not None
    assert [source.read(), source.read()] == [None, None]


def test_expression_classifier_answers_each_face_in_order_and_nothing_for_no_face() -> None:
    classifier: ExpressionClassifier = ConstantExpressionClassifier(Expression.SAD)

    predictions = classifier.classify(frame(0), [face(), face(), face()])

    assert [prediction.top for prediction in predictions] == [Expression.SAD] * 3
    assert list(classifier.classify(frame(0), [])) == []


def test_labelled_dataset_indexes_its_samples_and_raises_index_error_outside_them() -> None:
    sample = LabelledSample(np.zeros((48, 48), dtype=np.uint8), Expression.HAPPY)
    dataset: LabelledDataset = InMemoryLabelledDataset([sample])

    assert len(dataset) == 1
    assert dataset[0] is sample
    assert dataset.classes == tuple(Expression)
    for outside in (1, -1):
        with pytest.raises(IndexError):
            dataset[outside]
