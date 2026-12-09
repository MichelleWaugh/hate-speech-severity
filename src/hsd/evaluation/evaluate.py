from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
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
    parquet_path: Path
    max_length: int
    batch_size: int


def load_predictions(predictions_path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(predictions_path)
    if not frame["uid"].is_unique:
        raise ValueError("predictions contain duplicate uids")
    return frame


def load_thresholds(checkpoint: Path) -> dict[str, float]:
    raw = json.loads((checkpoint / "target_thresholds.json").read_text(encoding="utf-8"))
    return {name: float(raw[name]) for name in TARGET_NAMES}


def stack_column(frame: pd.DataFrame, column: str, width: int) ->
