"""Calibrating an exported model on the owner's validation takes (CAL-03): fit, re-measure, re-card."""

import dataclasses

import numpy as np
from numpy.typing import NDArray

from vultus.learning.domain import (
    Calibration,
    CardMetrics,
    ExpressionModelCard,
    FaceCropPolicy,
    LabelledArrays,
    fit_calibration,
)

from .evaluation import evaluate, score_all
from .ports import ExpressionScorer


class CalibratedScorer:
    """`scorer` with `calibration` applied to every row (an `ExpressionScorer`)."""

    def __init__(self, scorer: ExpressionScorer, calibration: Calibration | None) -> None:
        self._scorer = scorer
        self._calibration = calibration

    def score(self, images: NDArray[np.uint8]) -> NDArray[np.float32]:
        scores = self._scorer.score(images)
        return scores if self._calibration is None else self._calibration.apply(scores)


def calibrated_card(  # noqa: PLR0913 - the card's new facts, each named
    card: ExpressionModelCard,
    *,
    scorer: ExpressionScorer,
    validation: LabelledArrays,
    test: LabelledArrays,
    test_split: str,
    name: str,
    crop: FaceCropPolicy,
    fitted_on: str | None,
) -> ExpressionModelCard:
    """`card` for a byte copy of its model named `name`: faces cropped per `crop`, calibrated on `validation`
    (never when `fitted_on` is None) and its test metrics re-measured on `test` (`test_split`) with it."""
    calibration = (
        None
        if fitted_on is None
        else fit_calibration(score_all(scorer, validation.images), validation.labels, fitted_on=fitted_on)
    )
    matrix = evaluate(CalibratedScorer(scorer, calibration), test)
    return dataclasses.replace(
        card,
        name=name,
        model_file=f"{name}.onnx",
        crop=crop,
        calibration=calibration,
        test=CardMetrics(test_split, matrix),
    )
