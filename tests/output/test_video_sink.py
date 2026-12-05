"""REC-01, REC-02, REC-05 and NFR-04 for the video recorder."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from tests.golden import GOLDEN_HEIGHT, GOLDEN_WIDTH, golden_frame
from tests.output.test_frame_sink_contract import golden_frames, nobody_in, someone_in
from vultus.output.adapters.annotate import FrameAnnotator
from vultus.output.adapters.video import VideoFileSink
from vultus.output.domain import RecordingError, SinkSignal
from vultus.shared.domain import Frame


def recorded_fps(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    return fps


def decoded(path: Path) -> list[NDArray[np.uint8]]:
    capture = cv2.VideoCapture(str(path))
    frames: list[NDArray[np.uint8]] = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(np.asarray(image, dtype=np.uint8))
    capture.release()
    return frames


@pytest.mark.parametrize("name", ["out.mp4", "out.avi"])
def test_a_30_fps_run_is_recorded_frame_for_frame_at_its_size(tmp_path: Path, name: str) -> None:
    sink = VideoFileSink(tmp_path / name)
    signals = [sink.show(frame, nobody_in(frame)) for frame in golden_frames(30)]
    sink.close()

    images = decoded(tmp_path / name)

    assert signals == [SinkSignal.CONTINUE] * 30
    assert len(images) == 30
    assert recorded_fps(tmp_path / name) == 30.0
    assert {image.shape for image in images} == {(GOLDEN_HEIGHT, GOLDEN_WIDTH, 3)}


def test_the_recording_is_resampled_to_30_fps_from_the_first_frame(tmp_path: Path) -> None:
    sink = VideoFileSink(tmp_path / "gap.mp4")
    for index, timestamp in enumerate([5.0, 5.1]):
        frame = Frame(index, timestamp, golden_frame(index))
        sink.show(frame, nobody_in(frame))
    sink.close()

    assert len(decoded(tmp_path / "gap.mp4")) == 4


def test_the_recording_shows_the_annotations(tmp_path: Path) -> None:
    frame = golden_frames(1)[0]
    analysis = someone_in(frame)
    annotated = FrameAnnotator().annotate(frame, analysis).astype(np.int16)
    sink = VideoFileSink(tmp_path / "annotated.avi")
    sink.show(frame, analysis)
    sink.close()

    (recorded,) = decoded(tmp_path / "annotated.avi")

    off_annotation = np.abs(recorded.astype(np.int16) - frame.image.astype(np.int16)).mean()
    off_raw_frame = np.abs(recorded.astype(np.int16) - annotated).mean()
    assert off_raw_frame < off_annotation


def test_a_frame_of_another_size_is_a_recording_error(tmp_path: Path) -> None:
    sink = VideoFileSink(tmp_path / "sizes.mp4")
    first = Frame(0, 0.0, golden_frame(0))
    sink.show(first, nobody_in(first))
    bigger = Frame(1, 1 / 30, golden_frame(1, width=320, height=240))

    with pytest.raises(RecordingError, match=r"size changed"):
        sink.show(bigger, nobody_in(bigger))
    sink.close()


def test_closed_before_any_frame_writes_no_file(tmp_path: Path) -> None:
    sink = VideoFileSink(tmp_path / "nothing.mp4")
    sink.close()

    assert list(tmp_path.iterdir()) == []


def test_showing_after_close_is_a_recording_error(tmp_path: Path) -> None:
    sink = VideoFileSink(tmp_path / "closed.mp4")
    sink.close()
    frame = golden_frames(1)[0]

    with pytest.raises(RecordingError, match=r"closed"):
        sink.show(frame, nobody_in(frame))


@pytest.mark.parametrize("name", ["out.mkv", "out"])
def test_unsupported_formats_are_refused_up_front(tmp_path: Path, name: str) -> None:
    with pytest.raises(RecordingError, match=r"\.mp4 or \.avi"):
        VideoFileSink(tmp_path / name)


def test_an_unwritable_path_is_a_recording_error_on_the_first_frame(tmp_path: Path) -> None:
    sink = VideoFileSink(tmp_path / "missing" / "out.mp4")
    frame = golden_frames(1)[0]

    with pytest.raises(RecordingError, match=r"could not be opened"):
        sink.show(frame, nobody_in(frame))


def test_the_recording_carries_no_fps_overlay(tmp_path: Path) -> None:
    frame = golden_frames(1)[0]
    sink = VideoFileSink(tmp_path / "plain.avi")
    sink.show(frame, nobody_in(frame))
    sink.close()

    (recorded,) = decoded(tmp_path / "plain.avi")

    corner = (slice(0, 30), slice(0, 100))  # where the window draws "FPS --"
    assert np.abs(recorded[corner].astype(np.int16) - frame.image[corner].astype(np.int16)).mean() < 8
