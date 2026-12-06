"""Takes on disk (TAK-01..05): `<root>/<id>/take.json` plus `<expression>/<NNNN>.png|json` per kept face.

A take is written under `<root>/.staging/<id>/` and moved to `<root>/<id>/` only once `take.json` is written,
so a reader never sees half a take; an unfinished take is deleted (`discard`) or, after a hard kill, left in
`.staging` where readers ignore it.
"""

import json
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vultus.face.domain import pixel_square, replicate_crop
from vultus.learning.application.errors import DatasetError
from vultus.learning.application.ports import FaceCropper
from vultus.learning.domain import (
    STORED_SCALE,
    FaceCropPolicy,
    FaceSidecar,
    KeptFace,
    LabelledSample,
    TakeMeta,
    TakeSummary,
    face_sidecar,
    stored_side_for,
    take_counts,
)
from vultus.shared.domain import Expression, Frame, InvalidValueError

STAGING = ".staging"
TAKE_FILE = "take.json"
_STORED_CROP = FaceCropPolicy(scale=STORED_SCALE)
_MAX_COLLISIONS = 1000


def local_now() -> datetime:
    return datetime.now().astimezone()


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


class TakeFolderWriter:
    """Writes one take; its id is its start time `YYYYMMDD-HHMMSS`, then `-2`, `-3`… if taken (TAK-04)."""

    def __init__(  # noqa: PLR0913 - one parameter per recorded fact
        self,
        root: Path,
        *,
        started: datetime,
        tags: tuple[str, ...],
        source: str,
        camera: int | None,
        version: str,
        clock: Callable[[], datetime] = local_now,
    ) -> None:
        self._root = root
        self._started = started
        self._tags = tags
        self._source = source
        self._camera = camera
        self._version = version
        self._clock = clock
        self._counts = dict.fromkeys(Expression, 0)
        self._id, self._folder = _reserve(root, started)
        self._closed = False

    @property
    def take_id(self) -> str:
        return self._id

    def add(self, frame: Frame, face: KeptFace) -> None:
        square = pixel_square(_STORED_CROP.crop_box(face.box))
        pixels = replicate_crop(frame.image, square)
        stored_side = stored_side_for(square.side)
        if stored_side != square.side:
            pixels = cv2.resize(pixels, (stored_side, stored_side), interpolation=cv2.INTER_AREA)
        number = self._counts[face.expression] + 1
        folder = self._folder / face.expression.value
        folder.mkdir(exist_ok=True)
        encoded, png = cv2.imencode(".png", np.ascontiguousarray(pixels))
        if not encoded:
            msg = f"cannot encode a face of take {self._id} as PNG"
            raise DatasetError(msg)
        png.tofile(folder / f"{number:04d}.png")  # tofile: non-ASCII Windows paths, unlike imwrite
        sidecar = face_sidecar(
            expression=face.expression,
            seconds=face.seconds,
            frame_index=frame.index,
            score=face.score,
            frame_box=face.box,
            frame_keypoints=face.keypoints,
            square=(square.x, square.y, square.side),
        )
        _write_json(folder / f"{number:04d}.json", sidecar.to_json_dict())
        self._counts[face.expression] = number

    def kept(self, expression: Expression) -> int:
        return self._counts[expression]

    def finish(self, summary: TakeSummary) -> TakeMeta:
        if summary.resolution is None:
            msg = "a take without a single frame cannot be finished"
            raise InvalidValueError(msg)
        meta = TakeMeta(
            id=self._id,
            started=self._started,
            finished=max(self._clock(), self._started),
            tags=self._tags,
            source=self._source,
            camera=self._camera,
            resolution=summary.resolution,
            plan=summary.plan,
            sampler=summary.sampler,
            counts=take_counts(self._counts),
            frames_seen=summary.frames_seen,
            frames_with_several_faces=summary.frames_with_several_faces,
            version=self._version,
        )
        _write_json(self._folder / TAKE_FILE, meta.to_json_dict())  # last file: the take is complete
        final = self._root / self._id
        try:
            self._folder.rename(final)
        except OSError as error:
            msg = f"cannot move take {self._id} from {self._folder} to {final}: {error}"
            raise DatasetError(msg) from error
        self._closed = True
        return meta

    def discard(self) -> None:
        if not self._closed:
            shutil.rmtree(self._folder, ignore_errors=True)
            self._closed = True


def _reserve(root: Path, started: datetime) -> tuple[str, Path]:
    """The first free id for `started` and its staging folder, created (exclusive `mkdir`)."""
    staging = root / STAGING
    staging.mkdir(parents=True, exist_ok=True)
    base = started.strftime("%Y%m%d-%H%M%S")
    for n in range(1, _MAX_COLLISIONS + 1):
        take_id = base if n == 1 else f"{base}-{n}"
        if (root / take_id).exists():
            continue
        try:
            (staging / take_id).mkdir()
        except FileExistsError:
            continue
        return take_id, staging / take_id
    msg = f"no free take id for {base} under {root}"  # pragma: no cover - 1000 takes in one second
    raise DatasetError(msg)  # pragma: no cover


@dataclass(frozen=True, slots=True)
class StoredFace:
    image: Path
    sidecar: FaceSidecar


@dataclass(frozen=True, slots=True)
class StoredTake:
    """A complete take on disk."""

    meta: TakeMeta
    folder: Path

    def faces(self) -> list[StoredFace]:
        """Every stored face, in `tuple(Expression)` order then by number; `DatasetError` naming a sidecar
        that cannot be read or a missing image."""
        faces: list[StoredFace] = []
        for expression in Expression:
            folder = self.folder / expression.value
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.json")):
                image = path.with_suffix(".png")
                sidecar = _read_sidecar(path)
                if not image.is_file():
                    msg = f"{image} is missing (its sidecar is {path.name})"
                    raise DatasetError(msg)
                if sidecar.expression is not expression:
                    msg = f"{path} labels its face {sidecar.expression.value}, not {expression.value}"
                    raise DatasetError(msg)
                faces.append(StoredFace(image, sidecar))
        return faces


@dataclass(frozen=True, slots=True)
class TakeListing:
    """What a take root holds: complete takes (by id), abandoned staging folders, and folders that look like
    takes but cannot be read (with the reason)."""

    takes: tuple[StoredTake, ...]
    abandoned: tuple[str, ...]
    broken: tuple[tuple[str, str], ...]


def read_takes(root: Path) -> TakeListing:
    if not root.is_dir():
        return TakeListing((), (), ())
    staging = root / STAGING
    abandoned = tuple(sorted(p.name for p in staging.iterdir() if p.is_dir())) if staging.is_dir() else ()
    takes: list[StoredTake] = []
    broken: list[tuple[str, str]] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        try:
            takes.append(StoredTake(_read_meta(folder / TAKE_FILE), folder))
        except DatasetError as error:
            broken.append((folder.name, str(error)))
    return TakeListing(tuple(takes), abandoned, tuple(broken))


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        msg = f"{path} is missing"
        raise DatasetError(msg) from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        msg = f"{path} is not readable JSON ({error})"
        raise DatasetError(msg) from error


def _read_meta(path: Path) -> TakeMeta:
    try:
        meta = TakeMeta.from_json_dict(_read_json(path))
    except InvalidValueError as error:
        msg = f"{path}: {error}"
        raise DatasetError(msg) from error
    if meta.id != path.parent.name:
        msg = f"{path} is take {meta.id}, but its folder is {path.parent.name}"
        raise DatasetError(msg)
    return meta


def _read_sidecar(path: Path) -> FaceSidecar:
    try:
        return FaceSidecar.from_json_dict(_read_json(path))
    except InvalidValueError as error:
        msg = f"{path}: {error}"
        raise DatasetError(msg) from error


class CollectedDataset:
    """The faces of some takes as labelled model inputs, prepared by `cropper` from the stored crops; files
    are listed once, in take order then `StoredTake.faces` order (a `LabelledDataset`)."""

    def __init__(self, takes: Sequence[StoredTake], cropper: FaceCropper) -> None:
        self._faces = [(take.meta, face) for take in takes for face in take.faces()]
        self._cropper = cropper
        present = {face.sidecar.expression for _, face in self._faces}
        self._classes = tuple(expression for expression in Expression if expression in present)

    def __len__(self) -> int:
        return len(self._faces)

    def __getitem__(self, index: int) -> LabelledSample:
        if not 0 <= index < len(self._faces):
            msg = f"index {index} outside [0, {len(self._faces)})"
            raise IndexError(msg)
        _, face = self._faces[index]
        image = _read_image(face.image)
        pixels = self._cropper.crop(image, face.sidecar.box, face.sidecar.keypoints)
        return LabelledSample(pixels, face.sidecar.expression)

    @property
    def classes(self) -> tuple[Expression, ...]:
        return self._classes

    def take_of(self, index: int) -> str:
        return self._faces[index][0].id

    def tags_of(self, index: int) -> tuple[str, ...]:
        return self._faces[index][0].tags

    def face_px_of(self, index: int) -> float:
        return self._faces[index][1].sidecar.face_px


def _read_image(path: Path) -> NDArray[np.uint8]:
    encoded = np.fromfile(path, dtype=np.uint8) if path.is_file() else np.empty(0, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if image is None:
        msg = f"cannot decode {path}"
        raise DatasetError(msg)
    return np.asarray(image, dtype=np.uint8)
