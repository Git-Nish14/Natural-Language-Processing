# NLP Assignment 1: N-Gram Language Models

## Overview

This project builds and evaluates unigram, bigram, and trigram language models on the
Financial News Sentiment dataset. It covers n-gram frequency analysis (Task 1), perplexity
evaluation (Task 2), Laplace smoothing (Task 3), and linear interpolation (Task 4).

---

## Files

| File | Description |
|------|-------------|
| `main.py` | Complete implementation of all four tasks |
| `all-data.csv` | Financial news headlines dataset (4,846 records) |
| `Report.pdf` | Assignment report with results and analysis |
| `README.md` | This file |
| `requirements.txt` | Required Python packages |

The following plots are generated when you run `main.py`:

- `task1_top_unigrams.png`
- `task1_top_bigrams.png`
- `task1_top_trigrams.png`
- `task2_perplexity_no_smoothing.png`
- `task3_smoothing_comparison.png`
- `task4_interpolation.png`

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

Or manually:
```bash
pip install numpy pandas matplotlib scikit-learn
```

### 3. Run the script

```bash
python main.py
```

This prints task results to the terminal and saves all six plots in the same folder.

---

## Requirements

- Python 3.6 or higher
- See `requirements.txt` for the exact package versions used

---

## Dataset

The dataset is the **Sentiment Analysis for Financial News** dataset available on Kaggle.
The CSV has no header row. Columns are `sentiment` (negative / neutral / positive)
and `headline`.

---

## Task Summary

| Task | What it does |
|------|-------------|
| Task 1 | Extracts unigrams, bigrams, and trigrams; plots top-10 frequency charts |
| Task 2 | Trains all three models; reports full-test and seen-prediction perplexity |
| Task 3 | Applies Laplace smoothing; computes full-test perplexity over all tokens |
| Task 4 | Linear interpolation (lambda_uni=0.7, lambda_bi=0.2, lambda_tri=0.1) |
