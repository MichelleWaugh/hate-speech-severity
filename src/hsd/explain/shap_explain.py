from __future__ import annotations

import numpy as np
import shap

from hsd.explain.lime_explain import TOP_WORDS, Predictor

WORD_SPLIT_PATTERN: str = r"\W+"


def explain_with_shap(
    text: str,
    predictor: Predictor,
    names: list[str],
    label: int,
    seed: int = 42,
    max_evals: int = 500,
) -> list[tuple[str, float]]:
    masker = shap.maskers.Text(WORD_SPLIT_PATTERN)
    explainer = shap.Explainer(predictor, masker, output_names=names, seed=seed)
    explanation = explainer([text], max_evals=max_evals, silent=True)
    tokens = [str(token).strip() for token in explanation.data[0]]
    values = np.asarray(explanation.values[0])[:, label]
    pairs = zip(tokens, values, strict=True)
    weights = [(token, float(value)) for token, value in pairs if token]
    weights.sort(key=lambda item: abs(item[1]), reverse=True)
    return weights[:TOP_WORDS]