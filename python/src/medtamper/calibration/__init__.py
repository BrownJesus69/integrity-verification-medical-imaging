"""Validation-only calibration of statistical suspicion, never cryptographic proof."""


class CalibrationError(RuntimeError):
    """Invalid calibration inputs, folds, or artifact identity."""
