"""The one face-crop function (CRP-01..03): run time, the study, calibration and training all prepare a face
with it, so the pixels a model sees never drift between them."""

import cv2
import numpy as np
from numpy.typing import NDArray

from vultus.face.domain import alignment_map, eye_angle, pixel_square, replicate_crop
from vultus.learning.domain import FaceCropPolicy, ModelInterface
from vultus.shared.domain import BoundingBox

_COLOUR_NDIM = 3


class FacePixels:
    """A face as the model's input: the policy's square around `box` (turned to level the eyes when
    `aligned`), BT.601 grey, area-resized to the interface's side (a `FaceCropper`)."""

    def __init__(self, crop: FaceCropPolicy, interface: ModelInterface | None = None) -> None:
        self._crop = crop
        self._side = (interface or ModelInterface()).side

    @property
    def policy(self) -> FaceCropPolicy:
        return self._crop

    def crop(
        self, image: NDArray[np.uint8], box: BoundingBox, keypoints: NDArray[np.float32]
    ) -> NDArray[np.uint8]:
        square = pixel_square(self._crop.crop_box(box))
        if self._crop.aligned:
            pixels = cv2.warpAffine(
                image,
                alignment_map(square, box.center, eye_angle(keypoints)),
                (square.side, square.side),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        else:
            pixels = replicate_crop(image, square)
        grey = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if pixels.ndim == _COLOUR_NDIM else pixels
        return np.asarray(
            cv2.resize(grey, (self._side, self._side), interpolation=cv2.INTER_AREA), dtype=np.uint8
        )
