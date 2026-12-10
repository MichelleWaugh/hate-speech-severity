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
    matrix: np.ndarray, names: list[str], title: str, path: Path, value_format: str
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
    confidences = [point["confidence"] for point in
