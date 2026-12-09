# Stage 3 handoff

- Hugging Face repo: yourusername/hate-speech-severity-xlmr (private)
- Model: XLM-RoBERTa-base, 3 heads, original loss (lambda_severity 0.5, lambda_target 0.2)
- max_length: 128
- Target label order: race, religion, origin, gender, sexuality, age, disability, politics
- target_head_detach: false
- Text preprocessing: normalize_text(text, max_repeat=3), same function used in training
- Validation results (6 epochs): class accuracy 87.4%, class macro-F1 67.4%,
  severity accuracy 57.2%, severity macro-F1 56.2%,
  target macro-F1 49.4% at 0.5 threshold, about 60.4% with tuned thresholds
- Per-group thresholds: target_thresholds.json in the model folder
- Test set: not used yet, reserved for Stage 4
