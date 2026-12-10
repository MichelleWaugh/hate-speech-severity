# Stage 4 evaluation handoff

## Model

- Checkpoint: artifacts/model/best (original six-epoch model, tag v0.3-model)  
- Hugging Face repo: YOUR\_HF\_USERNAME/hate-speech-severity-xlmr (private)  
- Loss: L\_total \= L\_class \+ 0.5 L\_severity \+ 0.2 L\_target  
- max\_length 128, normalize\_text with max\_repeat 3  
- Target thresholds: artifacts/model/best/target\_thresholds.json (used as saved, not re-tuned)

## Results (validation split, 26,311 rows; test split, 26,312 rows)

| Metric | Validation | Test |
| :---- | :---- | :---- |
| Class accuracy | 0.8747 | 0.8738 |
| Class macro-F1 | 0.6735 | 0.6633 |
| Severity accuracy (harmful rows) | 0.5691 | 0.5699 |
| Severity macro-F1 (harmful rows) | 0.5603 | 0.5633 |
| Target macro-F1 (MHS rows, tuned thresholds) | 0.6029 | 0.5948 |
| Target subset accuracy | 0.4167 | 0.4248 |
| ECE, class head (15 bins) | 0.0792 | 0.0790 |

Class accuracy 0.874 on test meets the 0.80 minimum and exceeds the 0.80–0.85 target range.

## Findings

- Validation and test results agree closely. No sign of overfitting to the validation split.  
- Severity is the weakest head at about 57% accuracy. Its labels are rule-derived, so boundaries are soft.  
- Rare target groups (age, disability, politics) have few positive examples; see reports/eval/metrics.json per-label values.  
- Documented negative results from Stage 3 (not re-run): ordinal severity loss and per-label target weighting both scored worse than the original model.

## Outputs

- reports/eval/metrics.json (test)  
- reports/eval/top\_errors.csv (test)  
- reports/eval/figures/\*.png (test)  
- reports/eval\_val/ (validation, for comparison)