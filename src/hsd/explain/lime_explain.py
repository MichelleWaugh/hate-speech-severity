from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from lime.lime_text import LimeTextExplainer

from hsd.common.labels import CLASS_NAMES, SEVERITY_NAMES, TARGET_NAMES
from hsd.data.text import normalize_text

Predictor = Callable[[Sequence[str]], np.ndarray]

HEAD_CHOICES: tuple[str, ...] = ("class", "severity", "target")
TOP_WORDS: int = 10


def output_names(head: str, target_group: str | None = None) -> list[str]:
    if head == "class":
        return list(CLASS_NAMES)
    if head == "severity":
        return list(SEVERITY_NAMES)
    if head == "target" and target_group in TARGET_NAMES:
        return [f"not_{target_group}", str(target_group)]
    raise ValueError(f"unsupported head {head!r} or target group {target_group!r}")


def build_predictor(
    model: Any,
    tokenizer: Any,
    head: str = "class",
    target_group: str | None = None,
    max_length: int = 128,
    batch_size: int = 32,
) -> Predictor:
    names = output_names(head, target_group)

    def predict(texts: Sequence[str]) -> np.ndarray:
        cleaned = [normalize_text(str(text), max_repeat=3) for text in texts]
        batches: list[np.ndarray] = []
        for start in range(0, len(cleaned), batch_size):
            encoded = tokenizer(
                cleaned[start : start + batch_size],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                outputs = model(encoded["input_ids"], encoded["attention_mask"])
            logits = outputs[f"{head}_logits"].float()
            if head == "target":
                positive = torch.sigmoid(logits[:, TARGET_NAMES.index(names[1])])
                probabilities = torch.stack([1.0 - positive, positive], dim=1)
            else:
                probabilities = torch.softmax(logits, dim=1)
            batches.append(probabilities.cpu().numpy())
        return np.concatenate(batches)

    return predict


def explain_with_lime(
    text: str,
    predictor: Predictor,
    names: list[str],
    label: int,
    seed: int = 42,
    num_samples: int = 500,
) -> tuple[list[tuple[str, float]], str]:
    explainer = LimeTextExplainer(class_names=names, random_state=seed)
    explanation = explainer.explain_instance(
        text,
        predictor,
        labels=(label,),
        num_features=TOP_WORDS,
        num_samples=num_samples,
    )
    weights = [(str(word), float(weight)) for word, weight in explanation.as_list(label=label)]
    weights.sort(key=lambda item: abs(item[1]), reverse=True)
    return weights, explanation.as_html(labels=(label,))