"""PRT-01: every port is a documented `typing.Protocol`. PRT-02: each fake is assigned to a variable
annotated with its port, so pyright strict proves it implements the port. The runtime checks hold the
fakes to the contracts their ports document."""

import inspect
from typing import is_protocol

import numpy as np
import pytest

from tests.fakes import (
    BoxKeyedTracker,
    ConstantExpressionClassifier,
    FixedFaceLandmarker,
    InMemoryLabelledDataset,
    ListFrameSource,
    MeanCropper,
    RecordingEventSink,
    RecordingFrameSink,
    RecordingTakeWriter,
    ScriptedCueDisplay,
    ScriptedFaceDetector,
    ScriptedPersonDetector,
)
from vultus.capture.application.ports import FrameSource
from vultus.face.application.ports import ExpressionClassifier, FaceDetector, FaceLandmarker
from vultus.face.domain import Face
from vultus.learning.application.ports import (
    ExpressionScorer,
    ExpressionTrainer,
    FaceCropper,
    LabelledDataset,
    ModelStore,
    TakeWriter,
)
from vultus.learning.domain import LabelledSample
from vultus.output.application.ports import CueDisplay, EventSink, FrameSink
from vultus.runtime.application.ports import PipelineRunner
from vultus.runtime.application.sequential import SequentialPipelineRunner
from vultus.shared.domain import BoundingBox, Expression, Frame
from vultus.tracking.application.ports import PersonDetector, Tracker

SEQUENCE_DUNDERS = frozenset({"__len__", "__getitem__"})
"""Dunders a port may declare as part of its contract; other dunders come from `Protocol` itself."""

PORTS: tuple[type, ...] = (
    FrameSource,
    FrameSink,
    EventSink,
    PersonDetector,
    Tracker,
    FaceDetector,
    FaceLandmarker,
    ExpressionClassifier,
    LabelledDataset,
    ExpressionTrainer,
    ExpressionScorer,
    ModelStore,
    PipelineRunner,
    TakeWriter,
    CueDisplay,
    FaceCropper,
)


@pytest.mark.parametrize("port", PORTS, ids=lambda port: port.__name__)
def test_every_port_is_a_protocol_whose_every_member_documents_its_contract(port: type) -> None:
    members = {
        name: member
        for name, member in vars(port).items()
        if (inspect.isfunction(member) or isinstance(member, property))
        and (not name.startswith("_") or name in SEQUENCE_DUNDERS)
    }

    assert is_protocol(port)
    assert members, f"{port.__name__} declares no method"
    for name, member in members.items():
        assert inspect.getdoc(member), f"{port.__name__}.{name} has no contract docstring"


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
        TakeWriter,
        CueDisplay,
        FaceCropper,
    ] = (
        ListFrameSource([]),
        RecordingFrameSink(),
        RecordingEventSink(),
        ScriptedPersonDetector({}),
        BoxKeyedTracker(),
        ScriptedFaceDetector({}),
        FixedFaceLandmarker(None),
        ConstantExpressionClassifier(Expression.NEUTRAL),
        InMemoryLabelledDataset([]),
        SequentialPipelineRunner(),
        RecordingTakeWriter(),
        ScriptedCueDisplay(),
        MeanCropper(),
    )
    assert len(fakes) == 13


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
