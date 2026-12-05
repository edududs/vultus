from typing import Protocol

from vultus.shared.domain import Frame


class FrameSource(Protocol):
    """Where frames come from: a camera, a video file, a still image or the screen."""

    def read(self) -> Frame | None:
        """The next frame, or `None` once the source is exhausted.

        Frame indices strictly increase and timestamps never decrease. After the first `None`, every
        later call returns `None`, and so does every call after `close()`. A live source returns its
        most recent frame, never a stale one (NFR-02).
        """
        ...

    def close(self) -> None:
        """Release the device or file. Idempotent."""
        ...
