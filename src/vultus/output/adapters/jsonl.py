"""The event timeline as JSON lines (FR-09): one `event_record` per analysed frame, flushed line by line."""

import json
from pathlib import Path

from vultus.output.domain import EventsError, event_record
from vultus.shared.domain import SceneAnalysis


class JsonlEventSink:
    """Writes `path` from scratch (an existing file is replaced). Each line is on disk when `emit` returns, so
    an interrupted run keeps every frame written so far (EVT-04)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        try:
            self._file = path.open("w", encoding="utf-8", newline="\n", buffering=1)
        except OSError as error:
            raise _cannot_write(path, error) from error

    @property
    def path(self) -> Path:
        return self._path

    def emit(self, analysis: SceneAnalysis) -> None:
        line = json.dumps(event_record(analysis), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        try:
            self._file.write(line + "\n")
        except OSError as error:
            raise _cannot_write(self._path, error) from error

    def close(self) -> None:
        self._file.close()


def _cannot_write(path: Path, error: OSError) -> EventsError:
    return EventsError(f"cannot write events to {path}: {error.strerror or error}")
