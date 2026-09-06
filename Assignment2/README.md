# NLP Assignment 2: Multi-class Sentiment Analysis

## Overview

This project builds and compares Naive Bayes and Logistic Regression classifiers
for sentiment analysis on the Sentiment140 Twitter dataset. It covers text
preprocessing (Task 1), feature engineering with BoW and TF-IDF (Task 2),
Naive Bayes classification (Task 3), Logistic Regression (Task 4), and a full
model comparison (Task 5).

---

## Files

| File | Description |
|------|-------------|
| `main.py` | Complete implementation of all five tasks |
| `sentiment140.csv` | Sentiment140 Twitter dataset (1.6M tweets) |
| `Report.pdf` | Assignment report with results and analysis |
| `README.md` | This file |
| `requirements.txt` | Required Python packages |

Plots generated when you run `main.py`:

- `task1_class_distribution.png`
- `task1_tweet_length.png`
- `task2_top_features.png`
- `task3_nb_confusion_matrices.png`
- `task4_lr_confusion_matrices.png`
- `task5_model_comparison.png`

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

This prints task results to the terminal and saves all six plots in the same folder.
Runtime is approximately 10 to 15 minutes on a standard laptop.

---

## Requirements

- Python 3.6 or higher
- See `requirements.txt` for exact package versions used

---

## Dataset

The dataset is the **Sentiment140** dataset available on Kaggle.
Download from: https://www.kaggle.com/datasets/kazanova/sentiment140

Place the CSV in the same folder as `main.py` and name it `sentiment140.csv`.
The file has no header row. Columns are: target, ids, date, flag, user, text.

---

## Task Summary

| Task | What it does |
|------|-------------|
| Task 1 | Loads 200K tweets, cleans text, tokenises, applies Porter stemming, 80/20 split |
| Task 2 | BoW (CountVectorizer) and TF-IDF with unigrams and bigrams, 10K max features |
| Task 3 | MultinomialNB with 5-fold CV, test metrics, confusion matrices |
| Task 4 | Logistic Regression (liblinear) with 5-fold CV, test metrics, confusion matrices |
| Task 5 | Summary table and grouped bar chart comparing all four model-feature combinations |
