from __future__ import annotations

import argparse
import html
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from hsd.common.labels import TARGET_NAMES
from hsd.common.logging import get_logger
from hsd.common.seed import set_seed
from hsd.data.text import normalize_text
from hsd.explain.lime_explain import (
    HEAD_CHOICES,
    Predictor,
    build_predictor,
    explain_with_lime,
    output_names,
)
from hsd.models.multitask import XLMRMultiTask

logger = get_logger(__name__)

SAMPLE_COUNT: int = 20
PER_CLASS_SAMPLES: int = 5
THRESHOLDS_FILE: str = "target_thresholds.json"


def create_samples(
    parquet_path: Path, samples_path: Path, seed: int, stratified: bool = False
) -> None:
    columns = ["uid", "text", "split"] + (["label"] if stratified else [])
    frame = pd.read_parquet(parquet_path, columns=columns)
    validation = frame.loc[frame["split"] == "val"].sort_values("uid")
    if stratified:
        chosen = validation.groupby("label", group_keys=False).sample(
            n=PER_CLASS_SAMPLES, random_state=seed
        )
    else:
        chosen = validation.sample(n=SAMPLE_COUNT, random_state=seed)
    lines = [normalize_text(str(text), max_repeat=3) for text in chosen["text"]]
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"wrote {len(lines)} validation comments to {samples_path}")


def read_samples(samples_path: Path) -> list[str]:
    content = samples_path.read_text(encoding="utf-8")
    return [line for line in content.split("\n") if line.strip()]


def predicted_label(probabilities: np.ndarray, threshold: float | None) -> int:
    if threshold is None:
        return int(probabilities.argmax())
    return int(probabilities[1] >= threshold)


def render_table(weights: list[tuple[str, float]]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(word)}</td><td>{weight:+.4f}</td></tr>" for word, weight in weights
    )
    return f"<h3>SHAP</h3><table><tr><th>word</th><th>weight</th></tr>{rows}</table>"


def explain_comment(
    index: int,
    text: str,
    predictor: Predictor,
    names: list[str],
    threshold: float | None,
    seed: int,
    num_samples: int,
    use_shap: bool,
) -> tuple[dict[str, Any], str]:
    probabilities = predictor([text])[0]
    label = predicted_label(probabilities, threshold)
    weights, page = explain_with_lime(text, predictor, names, label, seed, num_samples)
    record: dict[str, Any] = {
        "index": index,
        "predicted_class": names[label],
        "probability": float(probabilities[label]),
        "method": "lime",
        "top_words": [{"word": word, "weight": weight} for word, weight in weights],
        "top_word_supports": bool(weights and weights[0][1] > 0),
    }
    if use_shap:
        from hsd.explain.shap_explain import explain_with_shap

        shap_weights = explain_with_shap(text, predictor, names, label, seed, num_samples)
        record["method"] = "lime+shap"
        record["shap_top_words"] = [
            {"word": word, "weight": weight} for word, weight in shap_weights
        ]
        page = page.replace("</body>", f"{render_table(shap_weights)}</body>")
    return record, page


def run_explanations(
    samples: list[str],
    predictor: Predictor,
    names: list[str],
    output_dir: Path,
    threshold: float | None = None,
    seed: int = 42,
    num_samples: int = 500,
    use_shap: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, text in enumerate(samples):
        record, page = explain_comment(
            index, text, predictor, names, threshold, seed, num_samples, use_shap
        )
        records.append(record)
        (output_dir / f"sample_{index:02d}.html").write_text(page, encoding="utf-8")
        elapsed = (time.monotonic() - started) / 60
        logger.info(f"explained {index + 1}/{len(samples)} after {elapsed:.1f} min")
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return summary_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Explain model predictions with LIME and SHAP")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model/best"))
    parser.add_argument("--samples", type=Path, default=Path("reports/explain/samples.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/explain"))
    parser.add_argument("--parquet-path", type=Path, default=Path("data/processed/dataset.parquet"))
    parser.add_argument("--make-samples", action="store_true")
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--head", choices=HEAD_CHOICES, default="class")
    parser.add_argument("--target-group", choices=TARGET_NAMES, default=None)
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shap", action="store_true")
    args = parser.parse_args(argv)
    if args.head == "target" and args.target_group is None:
        parser.error("--target-group is required when --head is target")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    if args.make_samples:
        create_samples(args.parquet_path, args.samples, args.seed, args.stratified)
        return 0
    samples = read_samples(args.samples)
    model = XLMRMultiTask.from_pretrained(args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    predictor = build_predictor(model, tokenizer, args.head, args.target_group)
    names = output_names(args.head, args.target_group)
    threshold = None
    if args.head == "target":
        thresholds = json.loads((args.checkpoint / THRESHOLDS_FILE).read_text(encoding="utf-8"))
        threshold = float(thresholds[args.target_group])
    output_dir = args.output_dir
    if args.head != "class":
        output_dir = output_dir / "_".join(filter(None, [args.head, args.target_group]))
    summary_path = run_explanations(
        samples,
        predictor,
        names,
        output_dir,
        threshold,
        args.seed,
        args.num_samples,
        args.shap,
    )
    logger.info(f"wrote summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())