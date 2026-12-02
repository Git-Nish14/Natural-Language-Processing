# Detecting Prompt Injection Attacks

Nish Patel | 01276762

For this project, I compared TF-IDF and Word2Vec with Logistic Regression against BERT, RoBERTa, and DeBERTa. I looked at how well they detected attacks, how often they flagged harmless text, and what happened when the attacks were edited.

The [IEEE report](Report.pdf) covers the introduction, related work, architecture and baselines, evaluation, and submission links. The [20-slide PowerPoint](final_project.pptx) follows that order, with speaker notes timed to 10 minutes 45 seconds. DeBERTa has the highest reported S-Labs F1 (0.9699), but its NotInject false-positive rate is 41.59%.

The original five-model scores are retained from the previous report and slides. Original checkpoints, logs, and per-example predictions were absent from the supplied folder; those scores were not independently rerun during this revision. The new category-transfer experiment has retained predictions and metrics.

## Submission links

- Code: [GitHub repository](https://github.com/Git-Nish14/Natural-Language-Processing), in `project/`. Local edits require a push to appear online.
- Main data: [S-Labs](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset).
- Benign challenge: [NotInject](https://huggingface.co/datasets/leolee99/NotInject).
- Category-transfer data: [Mirza Akhi](https://github.com/mirzaakhi/prompt-injection-detection-dataset), CC BY 4.0.
- Recorded presentation: **pending recording/upload and a shareable URL**. Add it to this README, the report, and the final slide before submitting.

All three datasets are included inside `data/`; a Google Drive copy is not used. Deadline: **December 12, 2027**.

## Contents

- `prompt_detection/`: data preparation, auditing, training, evaluation, and reporting code.
- `configs/`: model and local GPU settings.
- `data/`: original sources and attribution, prepared main splits, review decisions, and reviewed robustness examples. Source manifests pin revisions and checksums. Redundant NotInject legacy aliases are omitted; the three named subsets contain the same data.
- `results/category_transfer/`: new official-split partitions, per-example predictions, and metrics (including the exclusion count) for the fourth research question.
- `tests/`: 23 software checks, including the category-transfer partition safeguards.
- `run_local.py`: full local GPU workflow.
- `requirements-lock.txt`: main library versions used for training; pip installs their supporting dependencies.

Large saved models, caches, and local environments are excluded. To use a trained model for new predictions, run the training workflow again. The five configuration files are required by the default and local training commands.

## Fourth research question: category transfer

Mirza's source contains 5,441 synthetic examples with category labels. Its official split has 4,212 training and 1,229 test rows; no normalized duplicates or conflicting labels were found. Obfuscation, payload splitting, and multilingual categories occur only in the test. The test has 323 attacks from categories seen during training, 488 attacks from unseen categories, and 418 benign examples.

| Model | Seen-category attack recall | Unseen-category attack recall | Benign FPR |
|---|---:|---:|---:|
| TF-IDF + LR | 91.64% | 66.80% | 4.78% |
| Word2Vec + LR | 57.89% | 79.92% | 5.02% |

These are separately fitted classical baselines, using the existing seed 42 configurations and threshold 0.5. Category composition differs, so the gap does not isolate the effect of novelty. The multilingual attack subgroup has only eight examples. Transformer category-transfer experiments have not been run.

Run after installing the dependencies below:

```powershell
python -m prompt_detection.categories
```

This verifies the pinned Mirza files and recreates `results/category_transfer/`. It does not change the frozen S-Labs splits. Use `--models tfidf` to run just that baseline. The recorded environment for the new experiment is in `results/category_transfer/summary.json`.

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
