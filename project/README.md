# Detecting Prompt Injection Attacks

Nish Patel | 01276762

For this project, I compared TF-IDF and Word2Vec with Logistic Regression against BERT, RoBERTa, and DeBERTa. I looked at how well they detected attacks, how often they flagged harmless text, and what happened when the attacks were edited.

The complete findings are in [Report.pdf](Report.pdf). The [15-slide PowerPoint](final_project.pptx) presents the project, results, limitations, and future work. DeBERTa achieved the highest main-test F1 (0.9699). Its false-positive rate rose from 1.05% on that test to 41.59% on NotInject, so the high F1 is specific to this benchmark.

## Contents

- `prompt_detection/`: data preparation, auditing, training, evaluation, and reporting code.
- `configs/`: model and local GPU settings.
- `data/`: original sources and attribution, prepared splits, review decisions, and reviewed robustness examples.
- `tests/`: 21 software checks.
- `run_local.py`: full local GPU workflow.
- `requirements-lock.txt`: main library versions used for training; pip installs their supporting dependencies.

I collected the results in the report and left generated outputs, saved models, caches, and local environments out of the final folder. To use a trained model for new predictions, run the training workflow again.

## Run locally

Run commands from this `project` folder. Use Python 3.12 and a CUDA-capable NVIDIA GPU for the full comparison. The completed experiment used Python 3.12.16 and an RTX 5060 Laptop GPU with 8 GB VRAM.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_local.py --variants data/robustness/reviewed_local_20261124.jsonl
```

The workflow creates new `outputs/` and `findinf/` folders containing metrics, comparisons, checkpoints, and predictions.

For a CPU-only software check, install `-e .` instead of the full lock, then run the same test command. This does not run transformer training.

The included prepared splits already contain the reviewed exclusions. To rebuild from the raw sources, use:

```powershell
.\.venv\Scripts\python.exe -m prompt_detection download
.\.venv\Scripts\python.exe -m prompt_detection prepare
.\.venv\Scripts\python.exe -m prompt_detection apply-review --decisions data/interim/slabs_review_20261124.jsonl
.\.venv\Scripts\python.exe -m prompt_detection audit-near
```

Keep the reviewed splits fixed across models. Use validation data for checkpoint selection and future tuning; the previously inspected test results should not guide tuning. CUDA kernels may cause small numerical differences between runs. The report explains the limits of these results. The settings use the public pretrained model names; future downloads or different supporting dependencies can affect repeat runs.
