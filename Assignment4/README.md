# NLP Assignment 4: Neural Networks and Neural Language Modeling

## Overview

This project implements two neural network programs from scratch using NumPy.
Program 1 builds a spam classifier using pre-trained GloVe word embeddings and
compares two learning rates (0.001 and 0.01). Program 2 trains a feedforward
language model on the WikiText-2 dataset using SGD.

---

## Files

| File | Description |
|------|-------------|
| `main.py` | Complete implementation of both programs |
| `ham-spam.csv` | Email spam dataset (1,000 emails, balanced) |
| `report.pdf` | Assignment report with results and analysis |
| `README.md` | This file |
| `requirements.txt` | Required Python packages |

Plots generated when you run `main.py`:

- `prog1_loss.png` - LR comparison training curves for Program 1
- `prog1_evaluation.png` - Confusion matrix and metrics for Program 1
- `prog2_training.png` - Training loss and perplexity per epoch for Program 2

GloVe 6B vectors are downloaded automatically on first run (~822 MB, cached after).
WikiText-2 is already present in `wikitext-2-v1/`.

---

## Setup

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
pip install -r requirements.txt
```

### 3. Run the script

```bash
python main.py
```

This prints results to the terminal and saves all plots in the same folder.
Runtime is approximately 5 to 15 minutes on a standard laptop.
The first run takes longer due to the GloVe download.

---

## Requirements

- Python 3.6 or higher
- See `requirements.txt` for exact package versions used

---

## Implementation Notes

- GloVe 6B 50-dimensional pre-trained vectors are loaded from a downloaded text file
  (no gensim required).
- Program 2 vocabulary is capped at 1,500 words (a practical implementation choice;
  the assignment does not specify vocab size). All out-of-vocabulary words map to `<UNK>`.
- Program 2 uses 60,000 tokens from WikiText-2 (train + test files combined, capped
  for NumPy runtime as permitted by the assignment). An 80/20 split is applied before
  constructing context windows, giving 48,000 training and 12,000 test token pairs.

---

## Program Summary

| Program | What it does |
|---------|-------------|
| Program 1 - Task 1 | Load emails, NLTK tokenise, remove stopwords, average GloVe vectors |
| Program 1 - Task 2 | Two-layer MLP: 50 -> 128 (ReLU, dropout 0.5) -> 1 (sigmoid) |
| Program 1 - Task 3 | Backpropagation with Adam, trains with LR 0.001 and 0.01 for comparison |
| Program 1 - Task 4 | Accuracy, precision, recall, F1 on 20% held-out test set |
| Program 2 - Task 1 | WikiText-2, tokenise, lowercase, 80/20 split, vocab from training only |
| Program 2 - Task 2 | Feedforward LM: one-hot -> embed(50) -> concat -> 128(ReLU) -> 1500(softmax) |
| Program 2 - Task 3 | SGD optimizer, LR 0.01, batch size 64, 10 epochs, backpropagation |
| Program 2 - Task 4 | Perplexity on test set + sample next-word predictions |
