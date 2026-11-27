"""Validation of statistical scores and changed-pixel localization."""

from medtamper.evaluation.detection import (
    BinaryDetector,
    auprc,
    false_authenticity,
    risk_at_coverage,
)
from medtamper.evaluation.lesion import (
    aggregate_regions,
    components,
    dice_iou,
    hd95,
    region_detection,
    sensitivity_at_fp,
)
from medtamper.evaluation.metrics import auroc, dice, validation_metrics
from medtamper.evaluation.results import write_results
from medtamper.evaluation.stats import EvaluationError, bootstrap_ci, paired_bootstrap_ci

__all__ = [
    "BinaryDetector",
    "EvaluationError",
    "aggregate_regions",
    "auprc",
    "auroc",
    "bootstrap_ci",
    "components",
    "dice",
    "dice_iou",
    "false_authenticity",
    "hd95",
    "paired_bootstrap_ci",
    "region_detection",
    "risk_at_coverage",
    "sensitivity_at_fp",
    "validation_metrics",
    "write_results",
]
