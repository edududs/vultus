"""Learning domain: labelled samples, FER+ labels, splits, training values."""

from .arrays import CLASS_COUNT, MODEL_SIDE, LabelledArrays
from .collection import (
    STORED_MAX_SIDE,
    STORED_SCALE,
    TAKE_SCHEMA,
    FaceSidecar,
    KeptFace,
    PlanSettings,
    SamplerSettings,
    TakeMeta,
    TakeSummary,
    canonical_order,
    face_sidecar,
    normalise_tags,
    stored_side_for,
    take_counts,
)
from .ferplus import FERPLUS_COLUMNS, DropReason, majority_label
from .guidance import (
    CUE_HINTS,
    THUMBNAIL_SIDE,
    CollectPlan,
    Phase,
    PhaseKind,
    SparseSampler,
    capture_hint,
    luma,
    thumbnail,
)
from .json_fields import JsonFields
from .metrics import ConfusionMatrix
from .model_card import (
    CARD_SCHEMA,
    CLASS_NAMES,
    CardMetrics,
    ExpressionModelCard,
    FaceCropPolicy,
    ModelInterface,
    TrainingProvenance,
)
from .sample import LabelledSample
from .split import class_weights, stratified_holdout
from .training import EpochReport, TrainingConfig, TrainingSummary, is_better

__all__ = [
    "CARD_SCHEMA",
    "CLASS_COUNT",
    "CLASS_NAMES",
    "CUE_HINTS",
    "FERPLUS_COLUMNS",
    "MODEL_SIDE",
    "STORED_MAX_SIDE",
    "STORED_SCALE",
    "TAKE_SCHEMA",
    "THUMBNAIL_SIDE",
    "CardMetrics",
    "CollectPlan",
    "ConfusionMatrix",
    "DropReason",
    "EpochReport",
    "ExpressionModelCard",
    "FaceCropPolicy",
    "FaceSidecar",
    "JsonFields",
    "KeptFace",
    "LabelledArrays",
    "LabelledSample",
    "ModelInterface",
    "Phase",
    "PhaseKind",
    "PlanSettings",
    "SamplerSettings",
    "SparseSampler",
    "TakeMeta",
    "TakeSummary",
    "TrainingConfig",
    "TrainingProvenance",
    "TrainingSummary",
    "canonical_order",
    "capture_hint",
    "class_weights",
    "face_sidecar",
    "is_better",
    "luma",
    "majority_label",
    "normalise_tags",
    "stored_side_for",
    "stratified_holdout",
    "take_counts",
    "thumbnail",
]
