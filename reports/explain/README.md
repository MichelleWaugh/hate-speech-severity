# Explainability outputs

- samples.txt: 20 comments from the validation split (seed 42). It contains offensive text.
- summary.json: index, predicted class, probability, method, top words and whether the top word supports the prediction.
- sample_NN.html: one explanation page per comment.

## Method

On CPU with 500 samples, LIME alone took 20.0 minutes for 20 comments and LIME with SHAP took 32.9 minutes.
The top LIME word supported the predicted class in 9 of 20 comments.

## Limitations

- LIME and SHAP are approximations of the model's behaviour.
- Word importance is not causal.
- Results depend on the sampled perturbations, the seed and the number of samples.
- A positive weight does not mean the prediction is correct.
- Phrase meaning, sarcasm and context can be missed.
- Text after 128 tokens is cut off.
- Severity labels come from rules, so severity explanations reflect those rules.
