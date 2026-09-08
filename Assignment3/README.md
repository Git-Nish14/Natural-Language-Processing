# NLP Assignment 3: Word Representations and Embeddings

## Overview

This project builds and compares three word embedding models on the TED Talks corpus.
It covers data preprocessing (Part 1), Skip-Gram Word2Vec, PPMI, and TF-IDF implemented
from scratch (Part 2), cosine similarity comparison for selected word pairs (Part 3),
and heatmap visualisation (Part 4).

---

## Files

| File | Description |
|------|-------------|
| `main.py` | Complete implementation of all four parts |
| `transcripts.csv` | TED Talk transcripts dataset |
| `ted_main.csv` | TED Talk metadata dataset |
| `report.pdf` | Assignment report with results and analysis |
| `README.md` | This file |
| `requirements.txt` | Required Python packages |

Plots generated when you run `main.py`:

- `task4_word2vec_heatmap.png`
- `task4_ppmi_heatmap.png`
- `task4_tfidf_heatmap.png`
- `task4_model_comparison.png`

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

This prints results to the terminal and saves all four plots in the same folder.
Runtime is approximately 5 to 10 minutes on a standard laptop.

---

## Requirements

- Python 3.6 or higher
- See `requirements.txt` for exact package versions used

---

## Dataset

The dataset is the TED Talks collection. `transcripts.csv` contains the full spoken
transcripts used for model training. `ted_main.csv` contains talk metadata and is
not used by the models.

---

## Part Summary

| Part | What it does |
|------|-------------|
| Part 1 | Loads transcripts, cleans text, removes stopwords, builds vocabulary of 3,000 words |
| Part 2A | Skip-Gram Word2Vec from scratch with negative sampling, window size 5, embed dim 50 |
| Part 2B | PPMI from scratch using a co-occurrence matrix with window size 5 |
| Part 2C | TF-IDF from scratch across all TED Talk documents |
| Part 3 | Cosine similarity for four word pairs across all three models |
| Part 4 | Pairwise heatmaps and grouped bar chart comparison |
