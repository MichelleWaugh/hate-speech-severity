from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from hsd.common.labels import TARGET_NAMES
from hsd.common.logging import get_logger
from hsd.models.multitask import XLMRMultiTask
from hsd.training.datamodule import DynamicPaddingCollator
from hsd.training.tokenization import TokenizationConfig, tokenize_dataset

logger = get_logger(__name__)

SEED: int = 42
THRESHOLDS_FILE: str = "target_thresholds.json"
SPLIT_CHOICES: tuple[str, ...] = ("val", "test")
PREDICTION_COLUMNS: list[str] = [
    "uid",
    "source",
    "text",
    "y_class_true",
    "y_class_pred",
    "class_probs",
    "y_sev_true",
    "y_sev_pred",
    "sev_probs",
    "target_probs",
    "target_pred",
    "target_true",
    "has_targets",
]


@dataclass(frozen=True)
class PredictConfig:
    checkpoint: Path
    parquet_path: Path
    cache_dir: Path
    predictions_dir: Path
    split: str
    max_length: int
    batch_size: int
    num_workers: int
    tokenize_num_proc: int


class EvalBatchCollator:
    def __init__(self, base: DynamicPaddingCollator) -> None:
        self.base = base

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self.base(examples)
        batch["uid"] = [str(example["uid"]) for example in examples]
        batch["source"] = [str(example["source"]) for example in examples]
        return batch


def load_thresholds(checkpoint: Path) -> np.ndarray:
    raw = json.loads((checkpoint / THRESHOLDS_FILE).read_text(encoding="utf-8"))
    if set(raw) != set(TARGET_NAMES):
        raise ValueError(
            f"{THRESHOLDS_FILE} must define exactly {TARGET_NAMES}, got {sorted(raw)}"
        )
    return np.array([float(raw[name]) for name in TARGET_NAMES], dtype=np.float64)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def to_row_lists(array: np.ndarray) -> list[list[float]]:
    return [row.tolist() for row in array]


def load_split_dataset(config: PredictConfig, tokenizer_name: str) -> Dataset:
    tokenization_config = TokenizationConfig(
        parquet_path=config.parquet_path,
        cache_dir=config.cache_dir,
        tokenizer_name=tokenizer_name,
        max_length=config.max_length,
        num_proc=config.tokenize_num_proc,
    )
    splits = tokenize_dataset(tokenization_config)
    if config.split not in splits:
        raise KeyError(f"split {config.split!r} not found in tokenized cache")
    return splits[config.split].sort("length")


def build_loader(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    collator = EvalBatchCollator(DynamicPaddingCollator(tokenizer=tokenizer))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )


@torch.no_grad()
def run_inference(
    model: XLMRMultiTask,
    loader: DataLoader,
    device: torch.device,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    autocast_enabled = device.type == "cuda"
    autocast_dtype = torch.float16 if autocast_enabled else torch.bfloat16
    uids: list[str] = []
    sources: list[str] = []
    class_true: list[np.ndarray] = []
    severity_true: list[np.ndarray] = []
    target_true: list[np.ndarray] = []
    has_targets: list[np.ndarray] = []
    class_logits: list[np.ndarray] = []
    severity_logits: list[np.ndarray] = []
    target_logits: list[np.ndarray] = []

    for raw_batch in loader:
        input_ids = raw_batch["input_ids"].to(device, non_blocking=True)
        attention_mask = raw_batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled
        ):
            outputs = model(input_ids, attention_mask)
        class_logits.append(outputs["class_logits"].float().cpu().numpy())
        severity_logits.append(outputs["severity_logits"].float().cpu().numpy())
        target_logits.append(outputs["target_logits"].float().cpu().numpy())
        uids.extend(raw_batch["uid"])
        sources.extend(raw_batch["source"])
        class_true.append(raw_batch["label"].numpy())
        severity_true.append(raw_batch["severity"].numpy())
        target_true.append(raw_batch["targets"].numpy())
        has_targets.append(raw_batch["has_targets"].numpy())

    class_probs = softmax(np.concatenate(class_logits).astype(np.float64))
    severity_probs = softmax(np.concatenate(severity_logits).astype(np.float64))
    target_probs = sigmoid(np.concatenate(target_logits).astype(np.float64))
    target_pred = (target_probs >= thresholds).astype(np.int8)

    return pd.DataFrame(
        {
            "uid": uids,
            "source": sources,
            "y_class_true": np.concatenate(class_true).astype(np.int8),
            "y_class_pred": class_probs.argmax(axis=1).astype(np.int8),
            "class_probs": to_row_lists(class_probs.astype(np.float32)),
            "y_sev_true": np.concatenate(severity_true).astype(np.int16),
            "y_sev_pred": severity_probs.argmax(axis=1).astype(np.int8),
            "sev_probs": to_row_lists(severity_probs.astype(np.float32)),
            "target_probs": to_row_lists(target_probs.astype(np.float32)),
            "target_pred": to_row_lists(target_pred),
            "target_true": to_row_lists(np.concatenate(target_true).astype(np.int8)),
            "has_targets": np.concatenate(has_targets).astype(bool),
        }
    )


def attach_text(frame: pd.DataFrame, parquet_path: Path, split: str) -> pd.DataFrame:
    text_table = pd.read_parquet(parquet_path, columns=["uid", "text", "split"])
    text_table = text_table.loc[text_table["split"] == split, ["uid", "text"]]
    merged = frame.merge(text_table, on="uid", how="left", validate="one_to_one")
    if merged["text"].isna().any():
        raise ValueError("some predictions have no matching text in dataset.parquet")
    return merged


def validate_coverage(frame: pd.DataFrame, expected_rows: int) -> None:
    if not frame["uid"].is_unique:
        raise ValueError("predictions contain duplicate uids")
    if len(frame) != expected_rows:
        raise ValueError(f"predicted {len(frame)} rows, expected {expected_rows}")


def run_predict(config: PredictConfig) -> Path:
    device = select_device()
    model = XLMRMultiTask.from_pretrained(config.checkpoint, device=device)
    tokenizer = AutoTokenizer.from_pretrained(config.checkpoint)
    thresholds = load_thresholds(config.checkpoint)
    split_dataset = load_split_dataset(config, model.config.model_name)
    loader = build_loader(
        split_dataset, tokenizer, config.batch_size, config.num_workers, device
    )
    logger.info(f"running inference on {len(split_dataset)} {config.split} rows")
    frame = run_inference(model, loader, device, thresholds)
    frame = attach_text(frame, config.parquet_path, config.split)
    validate_coverage(frame, len(split_dataset))
    frame = frame[PREDICTION_COLUMNS]
    output_path = config.predictions_dir / f"predictions_{config.split}.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    logger.info(f"wrote {len(frame)} predictions to {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model/best"))
    parser.add_argument("--split", choices=SPLIT_CHOICES, required=True)
    parser.add_argument("--parquet-path", type=Path, default=Path("data/processed/dataset.parquet"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/tokenized"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("artifacts/eval"))
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tokenize-num-proc", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)
    config = PredictConfig(
        checkpoint=args.checkpoint,
        parquet_path=args.parquet_path,
        cache_dir=args.cache_dir,
        predictions_dir=args.predictions_dir,
        split=args.split,
        max_length=args.max_length,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tokenize_num_proc=args.tokenize_num_proc,
    )
    run_predict(config)


if __name__ == "__main__":
    main()
