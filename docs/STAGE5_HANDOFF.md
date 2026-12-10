# Stage 5 handoff: deployment

## What is ready
- Trained model on Hugging Face (private): veda0915/hate-speech-severity-xlmr
- Tag v0.3-model: training code. Tag v0.4-eval: evaluation code and results.
- Test results: reports/eval/metrics.json and reports/eval/figures/

## Get the model
Set HF_TOKEN (a Hugging Face token with read access) as an environment variable, then:

    from pathlib import Path
    from hsd.models.hub import pull_from_hub
    from hsd.models.multitask import XLMRMultiTask
    from transformers import AutoTokenizer

    local_dir = Path("artifacts/model/best")
    pull_from_hub("veda0915/hate-speech-severity-xlmr", local_dir)
    model = XLMRMultiTask.from_pretrained(local_dir).eval()
    tokenizer = AutoTokenizer.from_pretrained(local_dir)

## Preprocessing (required)
Every comment must go through normalize_text before tokenization:

    from hsd.data.text import normalize_text
    text = normalize_text(comment, max_repeat=3)

Skipping this makes predictions drift from what the model was trained on.

## Output rules
- Class: 0 neither, 1 offensive, 2 hate, 3 threat. Take the highest probability (softmax).
- Severity: 0 low, 1 medium, 2 high, 3 critical. Show it only when the class is offensive, hate or threat. Hide it when the class is neither.
- Target groups (sigmoid): report a group only when its probability is at or above its own threshold in target_thresholds.json (inside artifacts/model/best). Do not use 0.5.
- Show the raw probabilities as well.
- Tokenize with max_length 128. Longer input is cut off.

## Known limits to show users
- Severity is the weakest output (about 57% accuracy). Its labels are rule-derived.
- Age, disability and politics have few examples, so they are less reliable.

## Headline test results
Class accuracy 0.874 (meets the 0.80 minimum), class macro-F1 0.663, severity accuracy 0.570, severity macro-F1 0.563, target macro-F1 0.595.

## metrics.json schema
Top-level keys: schema_version, split, checkpoint, timestamp, configuration, class, severity, target, per_source, bootstrap, calibration, combined, errors. Each section is described in HANDOFF.md.

## Do not
- Do not re-tune thresholds or retrain on the test split.
- Do not commit model weights or the artifacts folder.
