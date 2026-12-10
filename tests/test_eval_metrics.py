from __future__ import annotations

import numpy as np

from hsd.evaluation.calibration import expected_calibration_error
from hsd.evaluation.metrics import class_metrics, severity_metrics, target_metrics


def test_class_metrics_perfect_predictions() -> None:
    y_true = np.array([0, 1, 2, 3])
    result = class_metrics(y_true, y_true)
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0


def test_class_metrics_known_accuracy() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    result = class_metrics(y_true, y_pred)
    assert abs(result["accuracy"] - 0.75) < 1e-9


def test_severity_mae_and_within_one() -> None:
    y_true = np.array([0, 1, 2, 3])
    y_pred = np.array([0, 2, 2, 1])
    result = severity_metrics(y_true, y_pred)
    assert abs(result["mae"] - 0.75) < 1e-9
    assert abs(result["within_one_accuracy"] - 0.75) < 1e-9


def test_target_subset_accuracy() -> None:
    y_true = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
    y_pred = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]])
    result = target_metrics(y_true, y_pred)
    assert abs(result["subset_accuracy"] - 0.5) < 1e-9


def test_ece_zero_for_perfectly_calibrated_confident_predictions() -> None:
    probabilities = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_true = np.array([0, 1])
    result = expected_calibration_error(probabilities, y_true, bins=10)
    assert result["ece"] < 1e-9
