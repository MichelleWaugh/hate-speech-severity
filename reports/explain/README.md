# Explainability outputs

## Files

- samples.txt: 20 random comments from the validation split (seed 42). It contains offensive text.
- samples_balanced.txt: 20 validation comments, 5 per true class (seed 42), ordered neither, offensive, hate, threat.
- summary.json and sample_NN.html: results for samples.txt.
- balanced/: results for samples_balanced.txt.

## Commands

    python -m hsd.explain.explain --make-samples
    python -m hsd.explain.explain --make-samples --stratified --samples reports/explain/samples_balanced.txt
    python -m hsd.explain.explain
    python -m hsd.explain.explain --shap
    python -m hsd.explain.explain --samples reports/explain/samples_balanced.txt --output-dir reports/explain/balanced --shap
    python -m hsd.explain.explain --head severity
    python -m hsd.explain.explain --head target --target-group religion

## Method

LIME removes words at random (500 perturbed copies by default) and fits a local linear model.
SHAP uses the partition explainer with a word-level text masker, which hides words instead of using a background set of comments. It runs only with --shap because it adds CPU time.

On CPU with 500 samples, LIME alone took 20.0 minutes for 20 comments and LIME with SHAP took 32.9 minutes.

## Results

On the random sample, the top LIME word supported the predicted class in 9 of 20 comments. Most of these comments are neither, so many weights are small.

On the balanced sample, the model predicted the true class for 18 of 20 comments: all neither, offensive and threat comments, and 3 of 5 hate comments. Two hate comments were predicted as offensive. The top LIME word supported the predicted class in 17 of 20 comments. LIME with SHAP took 28.7 minutes. Top words for threat comments were meaningful, for example kill, genocide and wipe. Some low-weight words looked like noise. This is a small sample and does not replace the test-split metrics.

## Limitations

- LIME and SHAP are approximations of the model's behaviour.
- Word importance is not causal.
- Results depend on the sampled perturbations, the seed and the number of samples.
- A positive weight does not mean the prediction is correct.
- Phrase meaning, sarcasm and context can be missed.
- Text after 128 tokens is cut off.
- Severity labels come from rules, so severity explanations reflect those rules.
- Explanations for the severity and target heads were checked on 20 random validation comments. Severity explanations were mostly uninformative, and target predictions near the threshold were often unrelated to the comment text, so the class head is the main explanation target.