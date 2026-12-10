from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    cohen_kappa_score,
)

from hsd.common.labels import CLASS_NAMES, SEVERITY_NAMES, TARGET_NAMES

BOOTSTRAP_RESAMPLES: int = 1000
BOOTSTRAP_SEED: int = 42
CONFIDENCE_LEVEL: float = 0.95


def class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    labels = list(range(len(CLASS_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    raw = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = raw.sum(axis=1, keepdims=True)
    normalized = np.divide(raw, row_sums, out=np.zeros_like(raw, dtype=np.float64), where=row_sums > 0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix_raw": raw.tolist(),
        "confusion_matrix_normalized": normalized.tolist(),
    }


def severity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    labels = list(range(len(SEVERITY_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    distance = np.abs(y_true.astype(np.int64) - y_pred.astype(np.int64))
    return {
        "rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_level": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(SEVERITY_NAMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "mae": float(distance.mean()),
        "within_one_accuracy": float((distance <= 1).mean()),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
        ),
    }


def target_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    return {
        "rows": int(y_true.shape[0]),
        "macro_f1": float(np.mean(f1)),
        "micro_f1": float(micro_f1),
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "subset_accuracy": float(np.all(y_true == y_pred, axis=1).mean()),
        "per_label": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(TARGET_NAMES)
        },
    }


def per_source_metrics(
    sources: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for source in sorted(set(sources.tolist())):
        mask = sources == source
        result[source] = {
            "rows": float(mask.sum()),
            "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
            "macro_f1": float(
                f1_score(
                    y_true[mask],
                    y_pred[mask],
                    labels=list(range(len(CLASS_NAMES))),
                    average="macro",
                    zero_division=0,
                )
            ),
        }
    return result


def bootstrap_interval(
    y_true: np.ndarray, y_pred: np.ndarray, metric: str, labels: list[int]
) -> dict[str, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    size = len(y_true)
    values = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for index in range(BOOTSTRAP_RESAMPLES):
        sample = rng.integers(0, size, size=size)
        if metric == "accuracy":
            values[index] = accuracy_score(y_true[sample], y_pred[sample])
        else:
            values[index] = f1_score(
                y_true[sample], y_pred[sample], labels=labels, average="macro", zero_division=0
            )
    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return {"estimate": float(np.mean(values)), "lower": float(lower), "upper": float(upper)}


def bootstrap_section(
    class_true: np.ndarray,
    class_pred: np.ndarray,
    severity_true: np.ndarray,
    severity_pred: np.ndarray,
) -> dict[str, dict[str, float]]:
    class_labels = list(range(len(CLASS_NAMES)))
    severity_labels = list(range(len(SEVERITY_NAMES)))
    return {
        "class_accuracy": bootstrap_interval(class_true, class_pred, "accuracy", class_labels),
        "class_macro_f1": bootstrap_interval(class_true, class_pred, "macro_f1", class_labels),
        "severity_accuracy": bootstrap_interval(
            severity_true, severity_pred, "accuracy", severity_labels
        ),
        "severity_macro_f1": bootstrap_interval(
            severity_true, severity_pred, "macro_f1", severity_labels
        ),
    }
