"""
Nish M Patel
ODU CS MS - 01276762
NLP Assignment 2 - Multi-class Sentiment Analysis
Run python main.py to generate all results and save figure plots.
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

import nltk
# Download the stop-word list and tokenizer data we need
for _pkg in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(_pkg, quiet=True)
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)

warnings.filterwarnings("ignore")

RANDOM_SEED  = 42
TEST_SIZE    = 0.20
SAMPLE_SIZE  = 200_000    # 100K per class; lower this if you want a faster run
MAX_FEATURES = 10_000     # vocabulary cap for both vectorizers
CV_FOLDS     = 5          # stratified k-fold cross-validation folds

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sentiment140.csv")
SAVE_DIR     = os.path.dirname(os.path.abspath(__file__))

# Sentiment140 uses 0 = negative and 4 = positive. The format doc mentions
# class 2 (neutral) but this dataset release has none, so it is binary.
LABEL_MAP   = {0: 0, 4: 1}
LABEL_NAMES = ["Negative", "Positive"]

plt.rcParams.update({
    "text.color": "black", "axes.labelcolor": "black",
    "axes.edgecolor": "black", "xtick.color": "black",
    "ytick.color": "black", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})


# Task 1: Load data, clean tweets, tokenise and stem.

# Keep negation words out of the stop-word list. Removing "not" or "never"
# would flip the meaning of phrases like "not good" or "never happy",
# which are very common in negative tweets.
_base_stops = set(nltk_stopwords.words("english"))
_negations  = {"no", "not", "nor", "never", "neither", "hardly",
               "scarcely", "barely", "nothing", "nowhere", "nobody"}
STOP_WORDS  = _base_stops - _negations

_stemmer = PorterStemmer()

# Pre-compile all regex patterns once - applying them to 200K tweets adds up
_re_url      = re.compile(r"https?://\S+|www\.\S+")
_re_mention  = re.compile(r"@\w+")
_re_html     = re.compile(r"&[a-z]+;")
_re_hashtag  = re.compile(r"#(\w+)")   # strip the # but keep the word itself
_re_nonalpha = re.compile(r"[^a-z\s]")
_re_spaces   = re.compile(r"\s+")


def clean_text(text):
    """
    Tweet-specific cleaning pipeline. URLs and @mentions carry no sentiment
    so they are stripped entirely. Hashtag symbols are removed but the word
    is kept because tags like #happy or #terrible are sentiment signals.
    Everything is lowercased and reduced to plain ASCII letters.
    """
    text = _re_url.sub("", text)
    text = _re_mention.sub("", text)
    text = _re_html.sub(" ", text)
    text = _re_hashtag.sub(r"\1", text)
    text = text.lower()
    text = _re_nonalpha.sub(" ", text)
    text = _re_spaces.sub(" ", text)
    return text.strip()


def tokenise_stem(text):
    """
    Split on whitespace, drop stop words and single-character tokens, then
    apply Porter stemming. Stemming collapses inflected forms - 'running',
    'runs', and 'runner' all become 'run' - which helps the model generalise
    across different forms of the same word.
    """
    tokens = [
        _stemmer.stem(t)
        for t in text.split()
        if t not in STOP_WORDS and len(t) > 1
    ]
    return " ".join(tokens)


def load_data(path):
    """
    Load the Sentiment140 CSV. The file has no header row; columns are
    target, ids, date, flag, user, text in that order. Only target and text
    are kept. Labels are remapped: 0 -> 0 (negative), 4 -> 1 (positive).
    A stratified sample of SAMPLE_SIZE rows keeps runtime manageable.
    """
    print("Loading dataset...")
    df = pd.read_csv(
        path, encoding="latin-1", header=None,
        names=["target", "ids", "date", "flag", "user", "text"]
    )
    df = df[["target", "text"]].copy()
    df["target"] = df["target"].map(LABEL_MAP)
    df.dropna(inplace=True)

    # Sample equal rows per class using concat instead of groupby.apply
    # to avoid the FutureWarning introduced in newer pandas versions
    per_class = SAMPLE_SIZE // len(LABEL_NAMES)
    parts = [df[df["target"] == lbl].sample(n=per_class, random_state=RANDOM_SEED)
             for lbl in sorted(df["target"].unique())]
    df = pd.concat(parts).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    print("  Loaded {:,} tweets ({:,} per class)".format(len(df), per_class))
    print("  Label distribution:")
    for idx, name in enumerate(LABEL_NAMES):
        print("    {} : {:,}".format(name, (df["target"] == idx).sum()))
    return df


def preprocess(df):
    """Run the full cleaning and stemming pipeline over every tweet."""
    print("Preprocessing tweets (cleaning + stemming)...")
    df = df.copy()
    df["clean"]     = df["text"].apply(clean_text)
    df["processed"] = df["clean"].apply(tokenise_stem)
    # Some tweets become empty strings after stripping URLs and punctuation
    df = df[df["processed"].str.strip().astype(bool)].reset_index(drop=True)
    print("  Remaining after cleaning: {:,}".format(len(df)))
    return df


def task1(df):
    print("=" * 65)
    print("TASK 1 - DATA PREPROCESSING")
    print("=" * 65)

    raw_len   = df["text"].str.len()
    clean_len = df["processed"].str.len()
    counts    = df["target"].value_counts().sort_index()

    print("  Avg raw tweet length       : {:.1f} chars".format(raw_len.mean()))
    print("  Avg processed tweet length : {:.1f} chars".format(clean_len.mean()))
    print()

    # Class distribution bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(LABEL_NAMES,
                  [int(counts.get(0, 0)), int(counts.get(1, 0))],
                  color=["#C44E52", "#4C72B0"], edgecolor="black", width=0.45)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + len(df) * 0.01,
                "{:,}".format(int(bar.get_height())),
                ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Tweets")
    ax.set_title("Class Distribution in the Sampled Dataset", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: "{:,.0f}".format(v)))
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    p = os.path.join(SAVE_DIR, "task1_class_distribution.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(p))

    # Side-by-side histograms showing tweet length before and after cleaning
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(raw_len.clip(upper=200), bins=40, color="0.65", edgecolor="black")
    axes[0].set_title("Raw tweet length (chars)", fontweight="bold")
    axes[0].set_xlabel("Characters")
    axes[0].set_ylabel("Tweets")
    axes[1].hist(clean_len.clip(upper=150), bins=40, color="0.65", edgecolor="black")
    axes[1].set_title("Processed tweet length (chars)", fontweight="bold")
    axes[1].set_xlabel("Characters")
    plt.suptitle("Tweet Length Before and After Preprocessing",
                 fontweight="bold", fontsize=13)
    plt.tight_layout()
    p = os.path.join(SAVE_DIR, "task1_tweet_length.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(p))



# Task 2: Build BoW and TF-IDF feature matrices.

def build_features(X_train, X_test):
    """
    Fit CountVectorizer (BoW) and TfidfVectorizer on the training text then
    transform both splits. Vectorizers are fit on training only - the test
    set is never seen during fitting so there is no information leakage.
    """
    print("Extracting features (BoW and TF-IDF)...")

    # Using unigrams + bigrams so phrases like 'not happy' or 'very good'
    # appear as single features rather than being split into isolated words.
    # min_df=3 drops terms that appear in fewer than 3 tweets, which removes
    # most typos and one-off hashtags without losing useful vocabulary.
    bow = CountVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2), min_df=3)
    X_train_bow = bow.fit_transform(X_train)
    X_test_bow  = bow.transform(X_test)
    print("  BoW    : {:,} features, train shape {}".format(
        len(bow.vocabulary_), X_train_bow.shape))

    # sublinear_tf=True applies log(1 + tf) instead of raw tf, which reduces
    # the outsized influence of words that repeat many times in one tweet.
    tfidf = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2),
                             min_df=3, sublinear_tf=True)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf  = tfidf.transform(X_test)
    print("  TF-IDF : {:,} features, train shape {}".format(
        len(tfidf.vocabulary_), X_train_tfidf.shape))

    return (X_train_bow, X_test_bow, bow,
            X_train_tfidf, X_test_tfidf, tfidf)


def task2(X_train_bow, X_train_tfidf, bow, tfidf):
    print("=" * 65)
    print("TASK 2 - FEATURE ENGINEERING")
    print("=" * 65)

    # Sum each feature column to get total occurrence across all training tweets
    bow_sums   = np.asarray(X_train_bow.sum(axis=0)).flatten()
    tfidf_sums = np.asarray(X_train_tfidf.sum(axis=0)).flatten()

    bow_names   = bow.get_feature_names_out()
    tfidf_names = tfidf.get_feature_names_out()

    # Only show unigrams in the chart - bigram labels are too long to read
    top_n = 15
    bow_uni_mask   = np.array([" " not in t for t in bow_names])
    tfidf_uni_mask = np.array([" " not in t for t in tfidf_names])

    bow_top_idx   = bow_sums[bow_uni_mask].argsort()[-top_n:][::-1]
    tfidf_top_idx = tfidf_sums[tfidf_uni_mask].argsort()[-top_n:][::-1]

    bow_top_terms   = bow_names[bow_uni_mask][bow_top_idx]
    tfidf_top_terms = tfidf_names[tfidf_uni_mask][tfidf_top_idx]
    bow_top_vals    = bow_sums[bow_uni_mask][bow_top_idx]
    tfidf_top_vals  = tfidf_sums[tfidf_uni_mask][tfidf_top_idx]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(bow_top_terms[::-1], bow_top_vals[::-1],
                 color="0.70", edgecolor="black")
    axes[0].set_title("Bag of Words - Top {} Unigrams".format(top_n), fontweight="bold")
    axes[0].set_xlabel("Total Count")
    axes[1].barh(tfidf_top_terms[::-1], tfidf_top_vals[::-1],
                 color="0.70", edgecolor="black")
    axes[1].set_title("TF-IDF - Top {} Unigrams".format(top_n), fontweight="bold")
    axes[1].set_xlabel("Summed TF-IDF Score")
    plt.suptitle("Most Prominent Features in Each Representation",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    p = os.path.join(SAVE_DIR, "task2_top_features.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(p))



# Shared evaluation helpers used by both classifiers.

def evaluate_model(model, X_test, y_test):
    """Compute test-set metrics and return them as a dictionary."""
    y_pred = model.predict(X_test)
    return {
        "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
        # weighted averages account for both classes equally on the balanced dataset
        "precision": round(float(precision_score(y_test, y_pred, average="weighted")), 4),
        "recall":    round(float(recall_score(y_test, y_pred, average="weighted")), 4),
        "f1":        round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def run_cv(model, X_train, y_train):
    """
    Run stratified k-fold cross-validation on the training set.
    n_jobs=-1 uses all available CPU cores to run folds in parallel.
    Returns mean and standard deviation for both accuracy and weighted F1.
    """
    cv  = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    f1  = cross_val_score(model, X_train, y_train, cv=cv,
                          scoring="f1_weighted", n_jobs=-1)
    return {
        "cv_accuracy_mean": round(float(acc.mean()), 4),
        "cv_accuracy_std":  round(float(acc.std()),  4),
        "cv_f1_mean":       round(float(f1.mean()),  4),
        "cv_f1_std":        round(float(f1.std()),   4),
    }


def plot_confusion_matrices(cm_bow, cm_tfidf, model_name, filename):
    """Save a side-by-side confusion matrix plot for BoW and TF-IDF features."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, cm, feat in zip(axes, [cm_bow, cm_tfidf], ["Bag of Words", "TF-IDF"]):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                    ax=ax, linewidths=0.5, cbar=False)
        ax.set_title("{} + {}".format(model_name, feat), fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("{} Confusion Matrices".format(model_name),
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(path))


def print_results(name, feat, metrics, cv):
    print("  {:<22} | Acc {:.3f}  Pre {:.3f}  Rec {:.3f}  F1 {:.3f} | "
          "CV Acc {:.3f} +/- {:.3f}".format(
              "{} + {}".format(name, feat),
              metrics["accuracy"], metrics["precision"],
              metrics["recall"], metrics["f1"],
              cv["cv_accuracy_mean"], cv["cv_accuracy_std"]))


# Task 3: Naive Bayes classifier with both feature sets.

def task3(X_train_bow, X_test_bow, X_train_tfidf, X_test_tfidf, y_train, y_test):
    print("=" * 65)
    print("TASK 3 - NAIVE BAYES CLASSIFICATION")
    print("=" * 65)

    # alpha=1.0 is Laplace smoothing - gives every unseen word a small
    # non-zero probability instead of killing the prediction entirely
    nb_bow   = MultinomialNB(alpha=1.0)
    nb_tfidf = MultinomialNB(alpha=1.0)

    print("  Running cross-validation...")
    cv_bow   = run_cv(MultinomialNB(alpha=1.0), X_train_bow,   y_train)
    cv_tfidf = run_cv(MultinomialNB(alpha=1.0), X_train_tfidf, y_train)

    print("  Training final models on the full training set...")
    nb_bow.fit(X_train_bow,   y_train)
    nb_tfidf.fit(X_train_tfidf, y_train)

    m_bow   = evaluate_model(nb_bow,   X_test_bow,   y_test)
    m_tfidf = evaluate_model(nb_tfidf, X_test_tfidf, y_test)

    print_results("Naive Bayes", "BoW",    m_bow,   cv_bow)
    print_results("Naive Bayes", "TF-IDF", m_tfidf, cv_tfidf)

    plot_confusion_matrices(
        m_bow["confusion_matrix"], m_tfidf["confusion_matrix"],
        "Naive Bayes", "task3_nb_confusion_matrices.png")

    return {
        "bow":   {**m_bow,   **cv_bow},
        "tfidf": {**m_tfidf, **cv_tfidf},
    }


# Task 4: Logistic Regression classifier with both feature sets.

def task4(X_train_bow, X_test_bow, X_train_tfidf, X_test_tfidf, y_train, y_test):
    print("=" * 65)
    print("TASK 4 - LOGISTIC REGRESSION CLASSIFICATION")
    print("=" * 65)

    # liblinear is the fastest solver for binary classification on high-dimensional
    # sparse data - it converges much quicker than lbfgs or saga here
    lr_bow   = LogisticRegression(max_iter=1000, solver="liblinear",
                                   C=1.0, random_state=RANDOM_SEED)
    lr_tfidf = LogisticRegression(max_iter=1000, solver="liblinear",
                                   C=1.0, random_state=RANDOM_SEED)

    print("  Running cross-validation (this may take a few minutes)...")
    cv_bow   = run_cv(LogisticRegression(max_iter=1000, solver="liblinear",
                                          C=1.0, random_state=RANDOM_SEED),
                      X_train_bow, y_train)
    cv_tfidf = run_cv(LogisticRegression(max_iter=1000, solver="liblinear",
                                          C=1.0, random_state=RANDOM_SEED),
                      X_train_tfidf, y_train)

    print("  Training final models on the full training set...")
    lr_bow.fit(X_train_bow,   y_train)
    lr_tfidf.fit(X_train_tfidf, y_train)

    m_bow   = evaluate_model(lr_bow,   X_test_bow,   y_test)
    m_tfidf = evaluate_model(lr_tfidf, X_test_tfidf, y_test)

    print_results("Logistic Regression", "BoW",    m_bow,   cv_bow)
    print_results("Logistic Regression", "TF-IDF", m_tfidf, cv_tfidf)

    plot_confusion_matrices(
        m_bow["confusion_matrix"], m_tfidf["confusion_matrix"],
        "Logistic Regression", "task4_lr_confusion_matrices.png")

    return {
        "bow":   {**m_bow,   **cv_bow},
        "tfidf": {**m_tfidf, **cv_tfidf},
    }


# Task 5: Compare all four model-feature combinations.

def task5(nb_results, lr_results):
    print("=" * 65)
    print("TASK 5 - MODEL COMPARISON AND ANALYSIS")
    print("=" * 65)

    models = [
        ("NB + BoW",    nb_results["bow"]),
        ("NB + TF-IDF", nb_results["tfidf"]),
        ("LR + BoW",    lr_results["bow"]),
        ("LR + TF-IDF", lr_results["tfidf"]),
    ]

    metrics = ["accuracy", "precision", "recall", "f1"]
    print("  {:<22} {:>10} {:>10} {:>10} {:>10}".format(
        "Model", "Accuracy", "Precision", "Recall", "F1"))
    print("  " + "-" * 66)
    for name, m in models:
        print("  {:<22} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}".format(
            name, m["accuracy"], m["precision"], m["recall"], m["f1"]))
    print()

    # Grouped bar chart - four metrics side by side for each model
    names  = [m[0] for m in models]
    vals   = {metric: [m[1][metric] for m in models] for metric in metrics}
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    x     = np.arange(len(names))
    width = 0.20
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals[metric], width,
                      label=metric.capitalize(), color=color,
                      edgecolor="black", linewidth=0.5)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    "{:.3f}".format(bar.get_height()),
                    ha="center", fontsize=7, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison - All Metrics", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: "{:.2f}".format(v)))
    plt.tight_layout()
    p = os.path.join(SAVE_DIR, "task5_model_comparison.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(p))



if __name__ == "__main__":
    df = load_data(DATASET_PATH)
    df = preprocess(df)

    task1(df)

    # Stratified split keeps the 50/50 class balance in both halves
    X_train, X_test, y_train, y_test = train_test_split(
        df["processed"], df["target"],
        test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=df["target"])
    print("  Train: {:,}  |  Test: {:,}".format(len(X_train), len(X_test)))

    (X_tr_bow, X_te_bow, bow_vec,
     X_tr_tfidf, X_te_tfidf, tfidf_vec) = build_features(X_train, X_test)
    task2(X_tr_bow, X_tr_tfidf, bow_vec, tfidf_vec)

    nb_results = task3(X_tr_bow, X_te_bow, X_tr_tfidf, X_te_tfidf, y_train, y_test)

    lr_results = task4(X_tr_bow, X_te_bow, X_tr_tfidf, X_te_tfidf, y_train, y_test)

    task5(nb_results, lr_results)


    print()
    print("All tasks complete. Plots saved to: {}".format(SAVE_DIR))
