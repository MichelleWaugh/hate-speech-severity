from __future__ import annotations

import numpy as np

EXPECTED_CALIBRATION_BINS: int = 15


def empty_bin(lower: float, upper: float) -> dict[str, float]:
    return {
        "bin_lower": lower,
        "bin_upper": upper,
        "confidence": 0.0,
        "accuracy": 0.0,
        "count": 0.0,
    }


def expected_calibration_error(
    probabilities: np.ndarray, y_true: np.ndarray, bins: int = EXPECTED_CALIBRATION_BINS
) -> dict[str, object]:
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    ece = 0.0
    curve: list[dict[str, float]] = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=False):
        if upper == 1.0:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)
        count = int(mask.sum())
        if count == 0:
            curve.append(empty_bin(float(lower), float(upper)))
            continue
        bin_confidence = float(confidences[mask].mean())
        bin_accuracy = float(correct[mask].mean())
        ece += (count / total) * abs(bin_accuracy - bin_confidence)
        curve.append(
            {
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "confidence": bin_confidence,
                "accuracy": bin_accuracy,
                "count": float(count),
            }
        )
    return {"ece": float(ece), "bins": bins, "reliability_curve": curve}
