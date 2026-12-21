# Takeover guide for Member 4 (user interface)

Run every command from the repository root in Windows PowerShell.

## 1. Access

Send your GitHub username to Michelle and your Hugging Face username to Veda. Accept both invitations.

## 2. Clone

    git clone https://github.com/MichelleWaugh/hate-speech-severity.git
    cd hate-speech-severity
    git checkout main
    git pull
    git tag

Expected: the tags include v0.3-model and v0.4-eval.

## 3. Install (Python 3.12)

    py -3.12 -m venv .venv
    Set-ExecutionPolicy -Scope Process RemoteSigned
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    pip install -e .
    python -m pytest
    python -m ruff check .

Expected: all tests pass and "All checks passed!".

## 4. Model

    $env:HF_TOKEN="your_read_token"
    python -c "from pathlib import Path; from hsd.models.hub import pull_from_hub; pull_from_hub('veda0915/hate-speech-severity-xlmr', Path('artifacts/model/best'))"

Expected: a "pulled" log line.

## 5. Smoke test

    python -c "from pathlib import Path; import torch; from transformers import AutoTokenizer; from hsd.models.multitask import XLMRMultiTask; from hsd.data.text import normalize_text; d=Path('artifacts/model/best'); m=XLMRMultiTask.from_pretrained(d); t=AutoTokenizer.from_pretrained(d); x=t(normalize_text('You are all wonderful people', max_repeat=3), truncation=True, max_length=128, return_tensors='pt'); o=m(x['input_ids'], x['attention_mask']); print(torch.softmax(o['class_logits'],1).shape, torch.softmax(o['severity_logits'],1).shape, torch.sigmoid(o['target_logits']).shape)"

Expected: torch.Size([1, 4]) torch.Size([1, 4]) torch.Size([1, 8])

## 6. Consistency test

reports/eval has no per-comment validation labels, so compare with reports/explain/summary.json.

    python -m hsd.explain.explain --output-dir artifacts/consistency --num-samples 100
        
        python -c "import json; a=json.load(open('reports/explain/summary.json', encoding='utf-8')); b=json.load(open('artifacts/consistency/summary.json', encoding='utf-8')); print(sum(x['predicted_class']==y['predicted_class'] for x,y in zip(a,b)), 'of', len(a))"

Expected: 20 of 20

## 7. Rules

Do not retrain, do not re-tune thresholds, and do not commit weights or the artifacts folder.

## 8. Building the interface

Read docs/STAGE5_HANDOFF.md, src/hsd/models/multitask.py, src/hsd/data/text.py and src/hsd/common/labels.py. Start in app/streamlit_app.py and add streamlit to requirements.txt.

- Use normalize_text with max_repeat=3 and max_length 128.
- Show severity only for offensive, hate or threat.
- Report a target group only at or above its value in target_thresholds.json.
- Show raw probabilities and known limits.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| HF_TOKEN is not set | Set it again in this terminal |
| 401, 403 or Repository Not Found | Accept the invitation and use a read token |
| No module named hsd | Activate .venv and run pip install -e . |
| OSError for xlm-roberta-base | The first load needs internet |
| No space left on device | Free several GB of disk space |
| OSError: No such file or directory with a very long torch path | Windows path length limit | Create the venv with a short path, for example py -3.12 -m venv C:\hsdenv |

## Test record

Tested by Member 3 on Windows with PowerShell 5.1, Python 3.12.x, in a fresh clone with a new virtual environment (created at C:\hsdclean).

| Step | Run by | Date | Python | Result |
| --- | --- | --- | --- | --- |
| 2 Clone and tags | Member 3 | 2026-12-20 | 3.12.x | v0.3-model and v0.4-eval present |
| 3 Install, pytest, ruff | Member 3 | 2026-12-20 | 3.12.x | 115 passed, all checks passed |
| 4 Model pull | Member 3 | 2026-12-20 | 3.12.x | multitask.pt and config files downloaded |
| 5 Smoke test | Member 3 | 2026-12-20 | 3.12.x | torch.Size([1, 4]) torch.Size([1, 4]) torch.Size([1, 8]) |
| 6 Consistency | Member 3 | 2026-12-20 | 3.12.x | 20 of 20 |