from pathlib import Path

import cv2

from vultus.output.adapters.annotate import FrameAnnotator
from vultus.output.domain import RECORDING_FPS, RecordingError, SinkSignal, fourcc_for, frames_due
from vultus.shared.domain import Frame, SceneAnalysis


class VideoFileSink:
    """Records the annotated frames at a constant frame rate, in real time (REC-01, REC-02).

    The file is created on the first frame, at that frame's size; a sink closed before any frame
    writes nothing (NFR-04).
    """

    def __init__(self, path: Path, *, fps: float = RECORDING_FPS) -> None:
        fourcc = fourcc_for(path)
        if fourcc is None:
            msg = f"cannot record {path}: use a .mp4 or .avi file"
            raise RecordingError(msg)
        self._path = path
        self._fourcc = cv2.VideoWriter.fourcc(*fourcc)
        self._fps = fps
        self._annotator = FrameAnnotator()
        self._writer: cv2.VideoWriter | None = None
        self._size = (0, 0)
        self._first_timestamp = 0.0
        self._written = 0
        self._closed = False

    def show(self, frame: Frame, analysis: SceneAnalysis) -> SinkSignal:
        writer = self._writer_for(frame)
        canvas = self._annotator.annotate(frame, analysis)
        due = frames_due(frame.timestamp, self._first_timestamp, self._fps, self._written)
        for _ in range(due):
            writer.write(canvas)
        self._written += due
        return SinkSignal.CONTINUE

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self._closed = True

    def _writer_for(self, frame: Frame) -> cv2.VideoWriter:
        size = (frame.width, frame.height)
        if self._closed:
            msg = f"recording {self._path} is already closed"
            raise RecordingError(msg)
        if self._writer is None:
            writer = cv2.VideoWriter(str(self._path), self._fourcc, self._fps, size)
            if not writer.isOpened():
                writer.release()
                msg = f"{self._path} could not be opened for writing"
                raise RecordingError(msg)
            self._writer, self._size, self._first_timestamp = writer, size, frame.timestamp
        elif size != self._size:
            msg = f"frame size changed from {self._size} to {size} while recording {self._path}"
            raise RecordingError(msg)
        return self._writer
