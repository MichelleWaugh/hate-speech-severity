from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hsd.common.labels import CLASS_NAMES, IGNORE_INDEX, TARGET_NAMES
from hsd.common.logging import get_logger

logger = get_logger(__name__)

TOP_ERROR_COUNT: int = 200
TOP_CONFUSION_PAIRS: int = 10
TOP_ERROR_COLUMNS: list[str] = [
    "uid",
    "source",
    "text",
    "y_class_true",
    "y_class_pred",
    "confidence",
    "class_probs",
]


def top_class_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    wrong = predictions["y_class_true"] != predictions["y_class_pred"]
    errors = predictions.loc[wrong].copy()
    errors["confidence"] = errors["class_probs"].map(
        lambda probs: float(max(probs))
    )
    ranked = errors.sort_values(["confidence", "uid"], ascending=[False, True])
    return ranked.head(TOP_ERROR_COUNT)[TOP_ERROR_COLUMNS].reset_index(drop=True)


def most_confused_pairs(predictions: pd.DataFrame) -> list[dict[str, Any]]:
    wrong = predictions["y_class_true"] != predictions["y_class_pred"]
    counts = (
        predictions.loc[wrong]
        .groupby(["y_class_true", "y_class_pred"])
        .size()
        .reset_index(name="count")
    )
    counts = counts.sort_values("count", ascending=False).head(TOP_CONFUSION_PAIRS)
    return [
        {
            "true": CLASS_NAMES[int(row["y_class_true"])],
            "predicted": CLASS_NAMES[int(row["y_class_pred"])],
            "count": int(row["count"]),
        }
        for _, row in counts.iterrows()
    ]


def target_group_error_rates(predictions: pd.DataFrame) -> dict[str, dict[str, float]]:
    mhs_rows = predictions.loc[predictions["has_targets"].astype(bool)]
    truth = np.array(mhs_rows["target_true"].tolist(), dtype=np.int64)
    predicted = np.array(mhs_rows["target_pred"].tolist(), dtype=np.int64)
    result: dict[str, dict[str, float]] = {}
    for index, name in enumerate(TARGET_NAMES):
        positives = int(truth[:, index].sum())
        missed = int(((truth[:, index] == 1) & (predicted[:, index] == 0)).sum())
        false_alarms = int(((truth[:, index] == 0) & (predicted[:, index] == 1)).sum())
        result[name] = {
            "true_positives_in_split": float(positives),
            "missed_count": float(missed),
            "missed_rate": float(missed / positives) if positives else 0.0,
            "false_alarm_count": float(false_alarms),
        }
    return result


def severity_error_split(predictions: pd.DataFrame) -> dict[str, float]:
    harmful = predictions.loc[predictions["y_sev_true"] != IGNORE_INDEX]
    true_levels = harmful["y_sev_true"].astype(np.int64)
    predicted_levels = harmful["y_sev_pred"].astype(np.int64)
    distance = (true_levels - predicted_levels).abs()
    wrong = distance[distance > 0]
    total_wrong = int(len(wrong))
    adjacent = int((wrong == 1).sum())
    distant = int((wrong >= 2).sum())
    return {
        "wrong_count": float(total_wrong),
        "adjacent_count": float(adjacent),
        "distant_count": float(distant),
        "adjacent_share": float(adjacent / total_wrong) if total_wrong else 0.0,
        "distant_share": float(distant / total_wrong) if total_wrong else 0.0,
    }


def write_error_analysis(predictions: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    top_errors = top_class_errors(predictions)
    csv_path = output_dir / "top_errors.csv"
    top_errors.to_csv(csv_path, index=False)
    summary = {
        "top_errors_written": int(len(top_errors)),
        "most_confused_pairs": most_confused_pairs(predictions),
        "target_group_error_rates": target_group_error_rates(predictions),
        "severity_error_split": severity_error_split(predictions),
    }
    logger.info(f"wrote {len(top_errors)} top errors to {csv_path}")
    return summary
