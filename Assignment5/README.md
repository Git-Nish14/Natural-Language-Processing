# NLP Assignment 5: Sequence Labeling with HMM and CRF

## Overview

This assignment implements an HMM and a linear-chain CRF from scratch. Tasks 1
and 2 compare the models on Brown POS tagging. Task 3 uses the CRF for named
entity recognition on the supplied GMB data. Task 4 brings together the results,
comparison, and error analysis for the final report.

All implementation code is in `main.py`, organized with short task comments.
NumPy provides array operations; probability estimation, Viterbi decoding,
forward-backward, gradients, training, and evaluation are implemented directly.

## Files

| File | Description |
|------|-------------|
| `main.py` | Complete implementation of all tasks |
| `report.pdf` | Methods, measured results, comparison, and error analysis |
| `pos_test.txt` | Shared labeled test set for Tasks 1 and 2 |
| `ner_test.txt` | Task 3 test set with words, POS tags, and BIO entity labels |
| `_extracted_brown/_extracted_brown/` | All 500 supplied Brown files |
| `gmb/GMB_dataset.txt` | Supplied GMB data |
| `requirements.txt` | NumPy dependency |
| `README.md` | Setup instructions and task summary |

## Setup

Open a terminal in the folder containing `main.py`.

### 1. Create and activate a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run the assignment

```bash
python main.py
```

The program trains all three models, prints metrics and error examples, and
recreates `pos_test.txt` and `ner_test.txt`. The report is supplied separately and
is not rewritten by the program. No data downloads are needed.

Training settings are near the top of `main.py`: five CRF epochs, learning rate
0.01, L2 coefficient 0.0001, and split seeds 42 for POS and 43 for NER. A full run
takes a few minutes on the machine used for the report; runtime varies.

## Data and Evaluation

All 500 Brown files are processed. The loader excludes 223 entire sentences
containing malformed rows or unsupported POS labels, preserving the raw data.
This leaves 51,885 sentences and 1,162,230 tokens. Both POS models train on 41,508
sentences and evaluate on the same 10,377 sentences (233,497 tokens).

The supplied GMB file contains 2,999 sentences and 66,161 tokens. Its split has
2,399 training sentences and 600 test sentences (13,684 tokens). The loader
preserves the file's Windows-1252 characters and literal quotation marks.

Identical word sequences stay in the same partition for both datasets. Feature
vocabularies use training data only. POS accuracy counts correctly tagged words.
NER precision, recall, and F1 require both the complete entity span and its type
to match. NER uses the POS annotations supplied with the dataset.

## Results

| Model | Held-out result |
|-------|-----------------|
| HMM POS | 93.99% accuracy |
| CRF POS | 95.84% accuracy |
| CRF NER | 77.72% precision, 73.89% recall, 75.76% F1 |

The CRF improves POS accuracy by 1.85 percentage points. The report explains the
largest confusions, errors on unseen words, entity boundary mistakes, and weak
performance on rare NER categories.

## Task Summary

| Task | What it does |
|------|-------------|
| Task 1 | Estimates HMM probabilities, applies Viterbi, and evaluates POS tags |
| Task 2 | Extracts POS features and trains/evaluates the CRF on the same split |
| Task 3 | Adds POS context and gazetteers for CRF NER; calculates entity metrics |
| Task 4 | Compares results and summarizes error analysis for the final report |

Required submission filename: `01276762_NLP_Module_5.zip`.
