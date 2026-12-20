import json

import numpy as np
import pandas as pd
import pytest
import torch

from hsd.explain.explain import create_samples, parse_args, read_samples, run_explanations
from hsd.explain.lime_explain import build_predictor, output_names

NAMES = ["neither", "offensive", "hate", "threat"]


def keyword_predictor(texts):
    rows = [[0.1, 0.1, 0.1, 0.7] if "kill" in text else [0.7, 0.1, 0.1, 0.1] for text in texts]
    return np.array(rows)


class StubTokenizer:
    def __call__(self, texts, **kwargs):
        ids = torch.ones((len(texts), 2), dtype=torch.long)
        return {"input_ids": ids, "attention_mask": ids}


def stub_model(input_ids, attention_mask):
    rows = input_ids.shape[0]
    return {
        "class_logits": torch.zeros(rows, 4),
        "severity_logits": torch.zeros(rows, 4),
        "target_logits": torch.zeros(rows, 8),
    }


@pytest.mark.parametrize(
    ("head", "group", "width"), [("class", None, 4), ("severity", None, 4), ("target", "race", 2)]
)
def test_predictor_returns_probabilities(head, group, width):
    predictor = build_predictor(stub_model, StubTokenizer(), head, group, batch_size=2)
    result = predictor(["a", "b", "c"])
    assert result.shape == (3, width)
    assert np.allclose(result.sum(axis=1), 1.0)


def test_target_head_needs_group():
    with pytest.raises(ValueError):
        output_names("target")
    with pytest.raises(SystemExit):
        parse_args(["--head", "target"])


def test_samples_come_from_validation_only(tmp_path):
    splits = ["train", "val", "test"] * 30
    frame = pd.DataFrame(
        {
            "uid": [f"{index:03d}" for index in range(90)],
            "text": [f"{split} comment {index}" for index, split in enumerate(splits)],
            "split": splits,
        }
    )
    frame.to_parquet(tmp_path / "dataset.parquet")
    create_samples(tmp_path / "dataset.parquet", tmp_path / "samples.txt", 42)
    samples = read_samples(tmp_path / "samples.txt")
    assert len(samples) == 20
    assert all(sample.startswith("val") for sample in samples)


@pytest.mark.parametrize("use_shap", [False, True])
def test_summary_records_supporting_top_word(tmp_path, use_shap):
    path = run_explanations(
        ["i will kill you today"],
        keyword_predictor,
        NAMES,
        tmp_path,
        num_samples=100,
        use_shap=use_shap,
    )
    record = json.loads(path.read_text())[0]
    assert record["predicted_class"] == "threat"
    assert record["top_words"][0]["word"] == "kill"
    assert record["top_word_supports"]
    assert "uid" not in record
    assert (tmp_path / "sample_00.html").exists()
    if use_shap:
        assert record["shap_top_words"][0]["word"] == "kill"

def test_stratified_samples_cover_every_class(tmp_path):
    labels = [0, 1, 2, 3] * 30
    frame = pd.DataFrame(
        {
            "uid": [f"{index:03d}" for index in range(120)],
            "text": [f"class{label} comment {index}" for index, label in enumerate(labels)],
            "split": ["val"] * 120,
            "label": labels,
        }
    )
    frame.to_parquet(tmp_path / "dataset.parquet")
    create_samples(tmp_path / "dataset.parquet", tmp_path / "balanced.txt", 42, stratified=True)
    samples = read_samples(tmp_path / "balanced.txt")
    assert len(samples) == 20
    for label in range(4):
        assert sum(sample.startswith(f"class{label}") for sample in samples) == 5