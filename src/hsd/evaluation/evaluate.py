from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hsd.common.labels import IGNORE_INDEX, TARGET_NAMES
from hsd.common.logging import get_logger
from hsd.evaluation.calibration import expected_calibration_error
from hsd.evaluation.error_analysis import write_error_analysis
from hsd.evaluation.metrics import (
    bootstrap_section,
    class_metrics,
    per_source_metrics,
    severity_metrics,
    target_metrics,
)
from hsd.evaluation.plots import render_figures

logger = get_logger(__name__)

SCHEMA_VERSION: str = "1.0"
SPLIT_CHOICES: tuple[str, ...] = ("val", "test")


@dataclass(frozen=True)
class EvaluationConfig:
    split: str
    checkpoint: Path
    predictions_path: Path
    output_dir: Path
    max_length: int
    batch_size: int


def load_predictions(predictions_path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(predictions_path)
    if not frame["uid"].is_unique:
        raise ValueError("predictions contain duplicate uids")
    return frame


def load_thresholds(checkpoint: Path) -> dict[str, float]:
    raw = json.loads(
        (checkpoint / "target_thresholds.json").read_text(encoding="utf-8")
    )
    return {name: float(raw[name]) for name in TARGET_NAMES}


def stack_column(frame: pd.DataFrame, column: str, width: int) -> np.ndarray:
    values = np.array(frame[column].tolist(), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"column {column} must have width {width}")
    return values


def build_sections(predictions: pd.DataFrame) -> dict[str, Any]:
    class_true = predictions["y_class_true"].to_numpy(dtype=np.int64)
    class_pred = predictions["y_class_pred"].to_numpy(dtype=np.int64)
    sources = predictions["source"].astype(str).to_numpy()

    harmful = predictions["y_sev_true"].to_numpy(dtype=np.int64) != IGNORE_INDEX
    severity_true = predictions.loc[harmful, "y_sev_true"].to_numpy(dtype=np.int64)
    severity_pred = predictions.loc[harmful, "y_sev_pred"].to_numpy(dtype=np.int64)

    mhs_rows = predictions["has_targets"].to_numpy(dtype=bool)
    mhs_frame = predictions.loc[mhs_rows]
    target_true = stack_column(mhs_frame, "target_true", len(TARGET_NAMES))
    target_pred = stack_column(mhs_frame, "target_pred", len(TARGET_NAMES))

    class_probs = stack_column(predictions, "class_probs", 4)

    class_section = class_metrics(class_true, class_pred)
    severity_section = severity_metrics(severity_true, severity_pred)
    target_section = target_metrics(
        target_true.astype(np.int64), target_pred.astype(np.int64)
    )
    calibration_section = expected_calibration_error(class_probs, class_true)

    combined = {
        "class_accuracy_all_rows": class_section["accuracy"],
        "class_rows": int(len(class_true)),
        "severity_accuracy_harmful_rows": severity_section["accuracy"],
        "severity_rows": int(len(severity_true)),
        "note": "class and severity accuracy are reported side by side, never averaged",
    }

    return {
        "class": class_section,
        "severity": severity_section,
        "target": target_section,
        "per_source": per_source_metrics(sources, class_true, class_pred),
        "bootstrap": bootstrap_section(
            class_true, class_pred, severity_true, severity_pred
        ),
        "calibration": calibration_section,
        "combined": combined,
    }


def build_report(
    config: EvaluationConfig,
    sections: dict[str, Any],
    error_summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "split": config.split,
        "checkpoint": str(config.checkpoint),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "model_name": "xlm-roberta-base",
            "max_length": config.max_length,
            "batch_size": config.batch_size,
            "target_thresholds": load_thresholds(config.checkpoint),
            "class_accuracy_minimum": 0.80,
            "class_accuracy_target_range": [0.80, 0.85],
        },
        **sections,
        "errors": error_summary,
    }


def run_evaluation(config: EvaluationConfig) -> Path:
    predictions = load_predictions(config.predictions_path)
    sections = build_sections(predictions)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    error_summary = write_error_analysis(predictions, config.output_dir)
    report = build_report(config, sections, error_summary)
    metrics_path = config.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_figures(
        predictions,
        sections,
        load_thresholds(config.checkpoint),
        config.output_dir,
    )
    logger.info(f"wrote evaluation report to {metrics_path}")
    return metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLIT_CHOICES, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model/best"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("artifacts/eval"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/eval"))
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = EvaluationConfig(
        split=args.split,
        checkpoint=args.checkpoint,
        predictions_path=args.predictions_dir / f"predictions_{args.split}.parquet",
        output_dir=args.output_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    run_evaluation(config)


if __name__ == "__main__":
    main()
