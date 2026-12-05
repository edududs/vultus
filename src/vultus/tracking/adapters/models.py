"""The pretrained models the tracking context needs, pulled with `vlts models pull` (AD-002, AD-006)."""

from vultus.shared.domain import ModelAsset

_OPENMMLAB = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"
_YOLOX_TINY = "yolox_tiny_8xb8-300e_humanart-6f3252f9"

PERSON_DETECTOR = ModelAsset(
    name="person-yolox-tiny",
    url=f"{_OPENMMLAB}/{_YOLOX_TINY}.zip",
    sha256="ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250",
    filename="yolox_tiny_humanart.onnx",
    license="Apache-2.0",
    archive_member=f"20230928/yolox_onnx/{_YOLOX_TINY}/end2end.onnx",
)
"""OpenMMLab YOLOX-tiny trained on COCO + HumanArt, people only; mmdeploy end2end ONNX with NMS in the graph,
input 1x3x416x416 BGR (no normalisation), outputs `dets` (N x 5) and `labels` (N)."""
