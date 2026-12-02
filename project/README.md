# Transformer-Based Detection of Prompt Injection Attacks

Nish Patel | 01276762

This project evaluates prompt injection detection as a binary text classification task. TF-IDF and averaged Word2Vec representations with Logistic Regression are compared with fine-tuned BERT, RoBERTa, and DeBERTa-v3. Evaluation covers attack detection, false alarms on legitimate inputs, edited attacks, and generalization to attack categories excluded from training.

The [IEEE report](Report.pdf) presents the introduction, literature survey, system architecture, evaluation, and references. The [19-slide presentation](final_project.pptx) summarizes the study and includes speaker notes.

## Research questions

1. How do the five classifiers compare on precision, recall, and F1 using shared test examples?
2. How does attack recall change under spacing edits, character substitutions, and paraphrases?
3. How often do legitimate inputs trigger false alarms, including security-related and multilingual text?
4. How does attack recall differ between categories represented in training and categories excluded from training?

## Code and data sources

- [Project code](https://github.com/Git-Nish14/Natural-Language-Processing/tree/main/project).
- [S-Labs Prompt Injection Dataset](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset): main training, validation, and test data.
- [NotInject](https://huggingface.co/datasets/leolee99/NotInject): benign-only false-positive evaluation.
- [Mirza Akhi's Prompt Injection Detection Dataset](https://github.com/mirzaakhi/prompt-injection-detection-dataset): category-transfer evaluation; CC BY 4.0.

All three datasets are included under `data/`. Source manifests record repository revisions and file checksums. Original dataset cards and the supplied Mirza license preserve attribution. NotInject uses its three named subsets; redundant legacy file aliases are excluded.

## Repository contents

| Path | Purpose |
|---|---|
| `Report.pdf` | Four-page IEEE-format report |
| `final_project.pptx` | Presentation slides and speaker notes |
| `prompt_detection/` | Data preparation, auditing, training, evaluation, and reporting implementation |
| `configs/` | Classical-model, transformer, and local GPU configurations |
| `data/` | Raw datasets, prepared main-study splits, review decisions, and edited attacks |
| `results/category_transfer/` | Category-transfer partitions, predictions, metrics, and environment metadata |
| `tests/` | 23 software checks covering metrics, data safeguards, saved-model consistency, and review records |
| `run_local.py` | Local five-model training and evaluation workflow |
| `pyproject.toml` | Package metadata and dependency groups |
| `requirements-lock.txt` | Direct dependency versions recorded for the main experiment |

## Experimental protocol

The main study uses the official S-Labs partitions after duplicate removal and documented close-match review. All five models share the prepared partitions. Validation F1 selects transformer checkpoints; the attack threshold remains fixed at 0.5. NotInject is excluded from training and checkpoint selection.

| Partition | Examples | Benign | Attack |
|---|---:|---:|---:|
| S-Labs training | 11,039 | 6,258 | 4,781 |
| S-Labs validation | 1,892 | 1,038 | 854 |
| S-Labs test | 2,101 | 1,050 | 1,051 |
| NotInject | 339 | 339 | 0 |

Close-match review excludes six training and 93 validation examples while retaining held-out copies. The edited-attack evaluation contains 24 selected originals and three approved variants per original. Review of close matches and attack edits was AI-assisted and lacked independent human validation.

## Main-study results

| Model | S-Labs F1 | NotInject false-positive rate |
|---|---:|---:|
| TF-IDF + Logistic Regression | 95.41% | 26.84% |
| Word2Vec + Logistic Regression | 95.72% | 63.72% |
| BERT | 92.54% | 58.11% |
| RoBERTa | 96.45% | 61.65% |
| DeBERTa-v3 | 96.99% | 41.59% |

DeBERTa has the highest reported S-Labs F1, while TF-IDF has the lowest aggregate NotInject false-positive rate. The contrast illustrates the limits of interpreting performance from a single source.

Main-study checkpoints, training logs, and per-example predictions are not distributed. Their absence prevents direct verification of main-study aggregate scores from archived predictions. Category-transfer predictions and metrics are included for direct verification. Reproduction of the main comparison requires retraining with the supplied workflow.

## Category-transfer results

Mirza's synthetic dataset contains 5,441 examples with source category labels. Its official split provides 4,212 training and 1,229 test examples. Normalized duplicate and conflicting-label checks exclude no rows. Obfuscation, payload splitting, and multilingual categories occur only in the test partition.

The test contains 323 attacks from categories represented in training, 488 attacks from excluded categories, and 418 benign inputs. Separate TF-IDF and Word2Vec classifiers use seed 42 and threshold 0.5.

| Model | Seen-category attack recall | Unseen-category attack recall | Benign false-positive rate |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 91.64% | 66.80% | 4.78% |
| Word2Vec + Logistic Regression | 57.89% | 79.92% | 5.02% |

Category composition differs between the two attack groups, so their recall gap does not isolate the effect of novelty. Only eight multilingual attacks are available. This extension evaluates the two classical baselines; transformer category-transfer experiments are outside its scope.

## Reproduction

The full comparison uses Python 3.12 and a CUDA-capable NVIDIA GPU. The reported main experiment used an RTX 5060 Laptop GPU with 8 GB VRAM. Commands below are executed from `project/`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_local.py --variants data/robustness/reviewed_local_20261124.jsonl
```

The workflow writes checkpoints, predictions, metrics, and comparisons to `outputs/` and `findinf/`. Generated directories, model caches, and local environments are excluded from version control. The dependency file pins direct libraries; supporting dependencies are resolved by pip.

Category-transfer evaluation uses the same environment:

```powershell
.\.venv\Scripts\python.exe -m prompt_detection.categories
```

This command verifies the pinned Mirza sources and regenerates `results/category_transfer/` without changing the S-Labs partitions. The `--models tfidf` option evaluates only that baseline. Environment versions are recorded in `results/category_transfer/summary.json`.

CPU-only software checks require the base package (`pip install -e .`). Category-transfer evaluation additionally requires the Word2Vec dependency group (`pip install -e ".[word2vec]"`). Neither operation requires transformer training.

## Data reconstruction

The bundled main-study splits include the documented exclusions. Reconstruction from the pinned raw sources follows this sequence:

```powershell
.\.venv\Scripts\python.exe -m prompt_detection download
.\.venv\Scripts\python.exe -m prompt_detection prepare
.\.venv\Scripts\python.exe -m prompt_detection apply-review --decisions data/interim/slabs_review_20261124.jsonl
.\.venv\Scripts\python.exe -m prompt_detection audit-near
```

## Limitations

The main comparison uses one seed and short public examples. Lexical overlap checks do not establish semantic independence. NotInject is a selected benign challenge rather than a representative user population, and the robustness sample is small and attack-only. Mirza category labels describe synthetic construction. No live application attack-success evaluation was conducted.

Dataset revisions are pinned, while transformer configurations reference public pretrained model names. Changes in downloaded model revisions, supporting dependencies, and CUDA execution can affect repeated runs. The inspected test sets are reserved for evaluation rather than subsequent model tuning.
