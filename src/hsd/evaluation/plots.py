from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hsd.common.labels import CLASS_NAMES, IGNORE_INDEX, SEVERITY_NAMES, TARGET_NAMES
from hsd.common.logging import get_logger

logger = get_logger(__name__)

FIGURE_DPI: int = 100
FIGURE_SIZE: tuple[float, float] = (7.0, 5.0)


def save_figure(figure: plt.Figure, path: Path) -> Path:
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def plot_confusion(
    matrix: np.ndarray,
    names: list[str],
    title: str,
    path: Path,
    value_format: str,
) -> Path:
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(names)), labels=names, rotation=30, ha="right")
    axis.set_yticks(range(len(names)), labels=names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(title)
    midpoint = float(matrix.max()) / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            color = "white" if float(value) > midpoint else "black"
            axis.text(
                column,
                row,
                format(value, value_format),
                ha="center",
                va="center",
                color=color,
            )
    return save_figure(figure, path)


def plot_precision_recall_f1(
    per_class: dict[str, dict[str, float]], title: str, path: Path
) -> Path:
    names = list(per_class)
    precision = [per_class[name]["precision"] for name in names]
    recall = [per_class[name]["recall"] for name in names]
    f1 = [per_class[name]["f1"] for name in names]
    positions = np.arange(len(names))
    width = 0.27
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(positions - width, precision, width, label="Precision")
    axis.bar(positions, recall, width, label="Recall")
    axis.bar(positions + width, f1, width, label="F1")
    axis.set_xticks(positions, labels=names)
    axis.set_ylim(0.0, 1.0)
    axis.set_title(title)
    axis.legend()
    return save_figure(figure, path)


def plot_reliability(curve: list[dict[str, float]], path: Path) -> Path:
    populated = [point for point in curve if point["count"] > 0]
    confidences = [point["confidence"] for point in populated]
    accuracies = [point["accuracy"] for point in populated]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="grey",
        label="Perfect calibration",
    )
    axis.plot(confidences, accuracies, marker="o", label="Class head")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Mean confidence in bin")
    axis.set_ylabel("Accuracy in bin")
    axis.set_title("Reliability diagram (class head)")
    axis.legend()
    return save_figure(figure, path)


def plot_severity_distribution(predictions: pd.DataFrame, path: Path) -> Path:
    harmful = predictions["y_sev_true"].to_numpy() != IGNORE_INDEX
    true_levels = predictions.loc[harmful, "y_sev_true"].to_numpy(dtype=np.int64)
    predicted_levels = predictions.loc[harmful, "y_sev_pred"].to_numpy(dtype=np.int64)
    true_counts = np.bincount(true_levels, minlength=len(SEVERITY_NAMES))
    predicted_counts = np.bincount(predicted_levels, minlength=len(SEVERITY_NAMES))
    positions = np.arange(len(SEVERITY_NAMES))
    width = 0.38
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(positions - width / 2, true_counts, width, label="True")
    axis.bar(positions + width / 2, predicted_counts, width, label="Predicted")
    axis.set_xticks(positions, labels=SEVERITY_NAMES)
    axis.set_ylabel("Number of harmful comments")
    axis.set_title("Severity distribution, true vs predicted (harmful rows)")
    axis.legend()
    return save_figure(figure, path)


def plot_per_source(per_source: dict[str, dict[str, float]], path: Path) -> Path:
    names = list(per_source)
    accuracy = [per_source[name]["accuracy"] for name in names]
    macro_f1_values = [per_source[name]["macro_f1"] for name in names]
    positions = np.arange(len(names))
    width = 0.38
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(positions - width / 2, accuracy, width, label="Accuracy")
    axis.bar(positions + width / 2, macro_f1_values, width, label="Macro-F1")
    axis.set_xticks(positions, labels=names)
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Class head by data source")
    axis.legend()
    return save_figure(figure, path)


def plot_target_f1(
    per_label: dict[str, dict[str, float]],
    thresholds: dict[str, float],
    path: Path,
) -> Path:
    f1 = [per_label[name]["f1"] for name in TARGET_NAMES]
    labels = [f"{name}\n(t={thresholds[name]:.2f})" for name in TARGET_NAMES]
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.bar(range(len(TARGET_NAMES)), f1)
    axis.set_xticks(
        range(len(TARGET_NAMES)), labels=labels, rotation=30, ha="right"
    )
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("F1")
    axis.set_title("Per-label target F1 (threshold shown under each label)")
    return save_figure(figure, path)


def render_figures(
    predictions: pd.DataFrame,
    metrics: dict[str, Any],
    thresholds: dict[str, float],
    output_dir: Path,
) -> list[Path]:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    class_section = metrics["class"]
    paths = [
        plot_confusion(
            np.array(class_section["confusion_matrix_raw"]),
            list(CLASS_NAMES),
            "Class confusion matrix (counts)",
            figures_dir / "class_confusion_raw.png",
            "d",
        ),
        plot_confusion(
            np.array(class_section["confusion_matrix_normalized"]),
            list(CLASS_NAMES),
            "Class confusion matrix (row-normalized)",
            figures_dir / "class_confusion_normalized.png",
            ".2f",
        ),
        plot_precision_recall_f1(
            class_section["per_class"],
            "Class precision, recall and F1",
            figures_dir / "class_precision_recall_f1.png",
        ),
        plot_reliability(
            metrics["calibration"]["reliability_curve"],
            figures_dir / "reliability.png",
        ),
        plot_severity_distribution(
            predictions, figures_dir / "severity_distribution.png"
        ),
        plot_per_source(metrics["per_source"], figures_dir / "per_source_class.png"),
        plot_target_f1(
            metrics["target"]["per_label"],
            thresholds,
            figures_dir / "target_f1.png",
        ),
    ]
    logger.info(f"rendered {len(paths)} figures to {figures_dir}")
    return paths
