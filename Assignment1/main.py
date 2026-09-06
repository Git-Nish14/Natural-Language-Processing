"""
Nish M Patel
ODU CS MS - 01276762
NLP Assignment 1 - N-Gram Language Models
Run python main.py to generate all results and save six figure plots.
"""

import os
import re
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from collections import Counter
from sklearn.model_selection import train_test_split

plt.rcParams.update({
    "text.color": "black", "axes.labelcolor": "black",
    "axes.edgecolor": "black", "xtick.color": "black",
    "ytick.color": "black", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})


RANDOM_SEED  = 42
TEST_SIZE    = 0.20
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all-data.csv")
SAVE_DIR     = os.path.dirname(os.path.abspath(__file__))

SENT_START = "<s>"    # sentence boundary prepended during training and evaluation
UNK_TOKEN  = "<UNK>" # replaces test words absent from the training vocabulary

# Interpolation weights — assignment order: unigram, bigram, trigram with [0.7, 0.2, 0.1]
LAMBDA_UNI = 0.70
LAMBDA_BI  = 0.20
LAMBDA_TRI = 0.10


# Load and prepare the headlines.

def load_data(path):
    """Read the CSV. No header row — columns are sentiment and headline."""
    df = pd.read_csv(path, encoding="latin-1", header=None,
                     names=["sentiment", "headline"])
    if df.empty or df.isnull().any().any():
        raise ValueError("Each row must contain a sentiment and a headline.")
    if not set(df["sentiment"]).issubset({"negative", "neutral", "positive"}):
        raise ValueError("Unexpected sentiment label in the CSV.")
    print("Loaded {:,} records".format(len(df)))
    print("Sentiment distribution:\n{}\n".format(
        df["sentiment"].value_counts().to_string()))
    return df


def clean_and_tokenise(text):
    """
    Extract lowercase ASCII words, keeping stop words in their original order.
    Punctuation separates words: 'net-sales' becomes ['net', 'sales'].
    Numbers are removed; contractions and accented words are split by this rule.
    """
    # Going with a simple regex instead of NLTK word_tokenize - handles hyphens
    # as word separators which actually works well for financial text.
    # The downside is contractions get split ("company's" -> "company", "s")
    # but for this corpus that seems like an acceptable trade-off.
    # Simple regex - no NLTK needed. Hyphens act as word separators so
    # "net-sales" becomes ["net", "sales"]. Possessives split too but
    # for financial headlines that is an acceptable trade-off.
    return re.findall(r"[a-z]+", text.lower())


def preprocess(df):
    df = df.copy()
    df["tokens"] = df["headline"].apply(clean_and_tokenise)
    if any(not tokens for tokens in df["tokens"]):
        raise ValueError("A headline contains no words after preprocessing.")
    return df


def build_vocab(train_lists):
    """Return the set of unique words found in training token lists.
    SENT_START is intentionally excluded — it is a context marker, not a
    prediction target, and must not appear in the smoothing denominator."""
    vocab = set()
    for tokens in train_lists:
        vocab.update(tokens)
    vocab.discard(SENT_START)
    # SENT_START can't be a prediction target - it's just a context marker.
    # If we left it in, V would be inflated by 1 and the smoothing would be off.
    return vocab


def apply_unk(tokens, vocab):
    """Replace any word not in the training vocabulary with UNK_TOKEN."""
    return [t if t in vocab else UNK_TOKEN for t in tokens]


# Task 1: Count and plot n-grams within each headline.

def build_ngram_counts(token_lists, n):
    """Slide an n-word window over every sentence and count every tuple."""
    if n < 1:
        raise ValueError("n must be positive.")
    counts = Counter()
    for tokens in token_lists:
        for i in range(len(tokens) - n + 1):
            counts[tuple(tokens[i : i + n])] += 1
    return counts


def plot_top_ngrams(counts, n, top_k=10):
    name_map = {1: "Unigram", 2: "Bigram", 3: "Trigram"}
    name  = name_map.get(n, "{}-gram".format(n))
    top    = counts.most_common(top_k)
    labels = [" ".join(g) for g, _ in top][::-1]
    values = [c for _, c in top][::-1]

    fig, ax = plt.subplots(figsize=(9, 4.1))
    bars  = ax.barh(labels, values, color="0.72", edgecolor="black", linewidth=0.5)
    max_v = max(values)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + max_v * 0.012,
                bar.get_y() + bar.get_height() / 2,
                "{:,}".format(val), va="center", fontsize=9)
    ax.set_xlim(0, max_v * 1.17)
    ax.set_xlabel("Occurrences in the full dataset", fontsize=11)
    ax.set_title("Top {} {}s  |  Financial News Corpus".format(top_k, name),
                 fontsize=13, fontweight="bold")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: "{:,.0f}".format(x)))
    plt.tight_layout()
    out = os.path.join(SAVE_DIR, "task1_top_{}s.png".format(name.lower()))
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(out))


def task1(df):
    print("=" * 65)
    print("TASK 1 - N-GRAM GENERATION")
    print("=" * 65)

    token_lists = df["tokens"].tolist()
    unigrams    = build_ngram_counts(token_lists, 1)
    bigrams     = build_ngram_counts(token_lists, 2)
    trigrams    = build_ngram_counts(token_lists, 3)

    print("  Unique unigrams : {:,}".format(len(unigrams)))
    print("  Unique bigrams  : {:,}".format(len(bigrams)))
    print("  Unique trigrams : {:,}\n".format(len(trigrams)))

    for label, counts, n in [("Unigrams", unigrams, 1),
                               ("Bigrams",  bigrams,  2),
                               ("Trigrams", trigrams, 3)]:
        print("  Top 10 {}:".format(label))
        for gram, cnt in counts.most_common(10):
            print("    {:<40}  {:>5,}".format(" ".join(gram), cnt))
        print()
        plot_top_ngrams(counts, n)

    return unigrams, bigrams, trigrams


# Task 2: Estimate probabilities from observed counts.

class UnigramModel:
    """P(w) = count(w) / total_tokens"""

    def __init__(self):
        self.counts = Counter()
        self.total  = 0

    def train(self, token_lists):
        self.counts.clear()
        self.total = 0
        for tokens in token_lists:
            self.counts.update(tokens)
            self.total += len(tokens)

    def prob(self, word):
        return self.counts.get(word, 0) / self.total if self.total else 0.0


class BigramModel:
    """
    P(w_i | w_{i-1}) = count(w_{i-1}, w_i) / count(w_{i-1} as context)

    context_counts records each word only at positions where it is followed
    by another word. Sentence-final words are never counted as contexts,
    giving the correct MLE estimate. Each sentence is padded with one SENT_START.
    """

    def __init__(self):
        self.context_counts = Counter()
        self.bigram_counts  = Counter()

    def train(self, token_lists):
        self.context_counts.clear()
        self.bigram_counts.clear()
        # Using context_counts instead of raw unigram counts for the denominator.
        # A word should only count as a context when it actually has something following
        # it - the sentence-final word never does. Without this fix, P(b|a) would be
        # underestimated if 'a' appears as a sentence-final word in some sentences.
        # context_counts only grows when a following word exists.
        # Sentence-final words are never contexts, so they stay out of
        # the denominator. Without this, P(w | prev) would be underestimated.
        for tokens in token_lists:
            padded = [SENT_START] + tokens
            for i in range(len(padded) - 1):
                self.context_counts[padded[i]] += 1
                self.bigram_counts[(padded[i], padded[i + 1])] += 1

    def prob(self, word, prev):
        denom = self.context_counts.get(prev, 0)
        return self.bigram_counts.get((prev, word), 0) / denom if denom else 0.0


class TrigramModel:
    """
    P(w_i | w_{i-2}, w_{i-1}) = count(w_{i-2}, w_{i-1}, w_i)
                                 / count((w_{i-2}, w_{i-1}) as context)

    context_counts records each word pair only at positions where it is
    followed by another word. Each sentence is padded with two SENT_START tokens.
    """

    def __init__(self):
        self.context_counts = Counter()
        self.trigram_counts = Counter()

    def train(self, token_lists):
        self.context_counts.clear()
        self.trigram_counts.clear()
        # Same idea as bigrams - only count a pair as a context when it precedes
        # something. The last two words in a sentence don't count.
        # Same logic as bigrams - count a pair as context only when it
        # has something following it. Last two words per sentence are skipped.
        for tokens in token_lists:
            padded = [SENT_START, SENT_START] + tokens
            for i in range(len(padded) - 2):
                self.context_counts[(padded[i], padded[i + 1])] += 1
                self.trigram_counts[(padded[i], padded[i + 1], padded[i + 2])] += 1

    def prob(self, word, prev1, prev2):
        denom = self.context_counts.get((prev1, prev2), 0)
        return self.trigram_counts.get((prev1, prev2, word), 0) / denom if denom else 0.0


def calculate_perplexity(model, test_lists, model_type="unigram"):
    """
    Full test-set perplexity as defined by the assignment.
    Returns math.inf immediately when any evaluated prediction has zero
    probability, because log(0) is undefined and the true perplexity is
    infinite. All words in every sentence are evaluated; bigrams and trigrams
    use SENT_START padding so the first word is always included.
    """
    # Using early return here - the moment we see a zero probability we know
    # the final answer is infinity, so there's no point continuing.
    log_sum = 0.0
    N       = 0
    # Early return the moment a zero is found - the perplexity is
    # already infinite and continuing would just be wasted computation.
    if model_type not in ("unigram", "bigram", "trigram"):
        raise ValueError("Unknown model type: {}".format(model_type))

    for tokens in test_lists:
        if model_type == "unigram":
            for w in tokens:
                p = model.prob(w)
                if p == 0.0:
                    return math.inf
                log_sum += math.log(p)
                N += 1

        elif model_type == "bigram":
            padded = [SENT_START] + tokens
            for i in range(1, len(padded)):
                p = model.prob(padded[i], padded[i - 1])
                if p == 0.0:
                    return math.inf
                log_sum += math.log(p)
                N += 1

        else:  # trigram
            padded = [SENT_START, SENT_START] + tokens
            for i in range(2, len(padded)):
                p = model.prob(padded[i], padded[i - 2], padded[i - 1])
                if p == 0.0:
                    return math.inf
                log_sum += math.log(p)
                N += 1

    return math.exp(-log_sum / N) if N else math.inf


def compute_seen_perplexity(model, test_lists, model_type="unigram"):
    """
    Supplementary diagnostic: perplexity computed only over positions
    with non-zero probability. Zero-probability predictions are counted
    separately. This score differs from full perplexity in both the
    denominator (N excludes zero-probability positions) and the numerator,
    so it cannot be compared directly against full perplexity values.
    """
    # This is a diagnostic only - useful for understanding where the model fails
    # but NOT a fair comparison with smoothed scores because each model evaluates
    # a different number of tokens (those it recognizes vs the full test set).
    log_sum  = 0.0
    N        = 0
    zero_ct  = 0

    for tokens in test_lists:
        if model_type == "unigram":
            for w in tokens:
                p = model.prob(w)
                if p > 0:
                    log_sum += math.log(p)
                    N += 1
                else:
                    zero_ct += 1

        elif model_type == "bigram":
            padded = [SENT_START] + tokens
            for i in range(1, len(padded)):
                p = model.prob(padded[i], padded[i - 1])
                if p > 0:
                    log_sum += math.log(p)
                    N += 1
                else:
                    zero_ct += 1

        else:
            padded = [SENT_START, SENT_START] + tokens
            for i in range(2, len(padded)):
                p = model.prob(padded[i], padded[i - 2], padded[i - 1])
                if p > 0:
                    log_sum += math.log(p)
                    N += 1
                else:
                    zero_ct += 1

    pp = math.exp(-log_sum / N) if N else math.inf
    return pp, zero_ct


def _bar_chart(labels, values, title, filename):
    """Show infinite scores as text, without giving them a finite bar height."""
    finite = [value for value in values if math.isfinite(value)]
    scale = max(finite) if finite else 1.0
    fig, ax = plt.subplots(figsize=(9, 4.3))
    for position, value in enumerate(values):
        if math.isfinite(value):
            ax.bar(position, value, color="0.72", edgecolor="black", width=0.55)
            ax.text(position, value + scale * 0.025, "{:,.2f}".format(value),
                    ha="center", fontsize=9)
        else:
            ax.text(position, scale * 0.08, "inf\n(no finite bar)",
                    ha="center", fontsize=9, fontstyle="italic")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylabel("Full-test perplexity", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0, scale * 1.22)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: "{:,.0f}".format(v)))
    plt.tight_layout()
    out = os.path.join(SAVE_DIR, filename)
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(out))


def task2(df):
    print("=" * 65)
    print("TASK 2 - N-GRAM LANGUAGE MODELS & PERPLEXITY")
    print("=" * 65)

    # Stratified split keeps sentiment proportions balanced in both sets
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED,
        stratify=df["sentiment"])
    # Stratifying by sentiment keeps the class proportions roughly equal
    # across train/test. It doesn't affect the language models but it's
    # good practice for any split on a class-imbalanced dataset.

    train_lists = train_df["tokens"].tolist()
    test_lists  = test_df["tokens"].tolist()

    # Vocabulary defined from training tokens only; SENT_START excluded
    vocab = build_vocab(train_lists)
    # Map unseen test words to UNK_TOKEN before evaluation
    test_unk = [apply_unk(tokens, vocab) for tokens in test_lists]

    total_test_tokens = sum(len(t) for t in test_lists)

    print("  Training samples         : {:,}".format(len(train_df)))
    print("  Test samples             : {:,}".format(len(test_df)))
    print("  Training vocabulary size : {:,}  (+ 1 UNK slot)".format(len(vocab)))
    print("  Total test tokens        : {:,}\n".format(total_test_tokens))

    uni = UnigramModel()
    bi = BigramModel()
    tri = TrigramModel()
    for model in (uni, bi, tri):
        model.train(train_lists)

    # All three unsmoothed models will almost certainly return infinity here.
    # Financial text has too many rare sequences for the training set to cover.
    # Full perplexity — returns inf when any prediction is zero
    uni_fp = calculate_perplexity(uni, test_unk, "unigram")
    bi_fp  = calculate_perplexity(bi,  test_unk, "bigram")
    tri_fp = calculate_perplexity(tri, test_unk, "trigram")

    # Supplementary diagnostic scores
    uni_sp, uni_z = compute_seen_perplexity(uni, test_unk, "unigram")
    bi_sp,  bi_z  = compute_seen_perplexity(bi,  test_unk, "bigram")
    tri_sp, tri_z = compute_seen_perplexity(tri, test_unk, "trigram")

    # All three models will almost certainly return infinity here because
    # financial text has too many rare sequences for training to cover everything.
    # The seen-only scores below give us a sense of quality on what IS covered.
    print("  Full test-set perplexity (inf when any prediction is zero):")
    print("  {:<12}  {:>12}  {:>24}".format(
        "Model", "Full PP", "Zero-prob predictions"))
    print("  " + "-" * 52)
    for lbl, fp, zc in [("Unigram", uni_fp, uni_z),
                         ("Bigram",  bi_fp,  bi_z),
                         ("Trigram", tri_fp, tri_z)]:
        fp_str = "inf" if fp == math.inf else "{:,.2f}".format(fp)
        print("  {:<12}  {:>12}  {:>24,}".format(lbl, fp_str, zc))

    print("\n  Supplementary seen-prediction perplexity"
          " (diagnostic; zero-probability positions excluded):")
    print("  {:<12}  {:>10}".format("Model", "Seen PP"))
    print("  " + "-" * 26)
    for lbl, pp in [("Unigram", uni_sp),
                    ("Bigram",  bi_sp),
                    ("Trigram", tri_sp)]:
        print("  {:<12}  {:>10.2f}".format(lbl, pp))
    print()

    # Coverage distinguishes the unsmoothed models when all full scores are inf.
    fig, ax = plt.subplots(figsize=(9, 4.2))
    zeros = [uni_z, bi_z, tri_z]
    bars = ax.bar(["Unigram", "Bigram", "Trigram"], zeros,
                  color="0.72", edgecolor="black", width=0.5)
    for bar, count in zip(bars, zeros):
        ax.text(bar.get_x() + bar.get_width() / 2,
                count + total_test_tokens * 0.02,
                "{:,} ({:.1%})".format(count, count / total_test_tokens), ha="center")
    ax.set_ylim(0, total_test_tokens * 1.1)
    ax.set_ylabel("Zero-probability predictions")
    ax.set_title("Unsmoothed models: prediction coverage\n"
                 "Full-test perplexity is infinite for all three models",
                 fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: "{:,.0f}".format(v)))
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR, "task2_perplexity_no_smoothing.png"),
                dpi=180, bbox_inches="tight")
    plt.close(fig)

    return (uni, bi, tri), (train_df, test_df), vocab, (uni_sp, bi_sp, tri_sp)


# Task 3: Add-one smoothing over a fixed vocabulary.

def prediction_vocab(vocab):
    """Reserve one unknown target; sentence-start markers are context only."""
    return (set(vocab) - {SENT_START}) | {UNK_TOKEN}


def mapped_context(word, vocab):
    """Keep start markers while mapping unknown context words to <UNK>."""
    return word if word == SENT_START or word in vocab else UNK_TOKEN

# The Laplace smoothing version. Adding 1 to every count and V to the
# denominator keeps the distribution valid - probabilities still sum to 1.
# The trickiest part is making sure all three models use the same V so
# that interpolation works correctly later.
class UnigramLaplace:
    """
    Add-one smoothing: P(w) = (count(w) + 1) / (total + V)
    V = len(training_vocab) + 1  (the +1 is for UNK_TOKEN).
    Test words are mapped to UNK_TOKEN before calling prob(), so all test
    predictions fall within the defined vocabulary of size V.
    """

    def __init__(self):
        self.counts     = Counter()
        self.total      = 0
        self.vocab_size = 0

    def train(self, token_lists, vocab):
        self.counts.clear()
        self.total = 0
        self.vocab = prediction_vocab(vocab)
        token_lists = [apply_unk(tokens, self.vocab) for tokens in token_lists]
        for tokens in token_lists:
            self.counts.update(tokens)
            self.total += len(tokens)
        self.vocab_size = len(self.vocab)

    def prob(self, word):
        word = word if word in self.vocab else UNK_TOKEN
        return (self.counts.get(word, 0) + 1) / (self.total + self.vocab_size)


class BigramLaplace:
    """
    Add-one smoothing:
        P(w_i | w_{i-1}) = (count(w_{i-1}, w_i) + 1) / (context_count(w_{i-1}) + V)
    V = len(training_vocab) + 1  (SENT_START is a context marker, not a
    prediction target, and is excluded from V).
    context_counts records only positions where w_{i-1} has a following word.
    """

    def __init__(self):
        self.context_counts = Counter()
        self.bigram_counts  = Counter()
        self.vocab_size     = 0

    def train(self, token_lists, vocab):
        self.context_counts.clear()
        self.bigram_counts.clear()
        self.vocab = prediction_vocab(vocab)
        token_lists = [apply_unk(tokens, self.vocab) for tokens in token_lists]
        for tokens in token_lists:
            padded = [SENT_START] + tokens
            for i in range(len(padded) - 1):
                self.context_counts[padded[i]] += 1
                self.bigram_counts[(padded[i], padded[i + 1])] += 1
        self.vocab_size = len(self.vocab)

    def prob(self, word, prev):
        word = word if word in self.vocab else UNK_TOKEN
        prev = mapped_context(prev, self.vocab)
        num   = self.bigram_counts.get((prev, word), 0) + 1
        denom = self.context_counts.get(prev, 0) + self.vocab_size
        return num / denom


class TrigramLaplace:
    """
    Add-one smoothing:
        P(w_i | w_{i-2}, w_{i-1}) = (count(tri) + 1) / (context_count(bi) + V)
    V = len(training_vocab) + 1  (SENT_START tokens are context markers only).
    context_counts records only pairs that have a following word.
    """

    def __init__(self):
        self.context_counts = Counter()
        self.trigram_counts = Counter()
        self.vocab_size     = 0

    def train(self, token_lists, vocab):
        self.context_counts.clear()
        self.trigram_counts.clear()
        self.vocab = prediction_vocab(vocab)
        token_lists = [apply_unk(tokens, self.vocab) for tokens in token_lists]
        for tokens in token_lists:
            padded = [SENT_START, SENT_START] + tokens
            for i in range(len(padded) - 2):
                self.context_counts[(padded[i], padded[i + 1])] += 1
                self.trigram_counts[(padded[i], padded[i + 1], padded[i + 2])] += 1
        self.vocab_size = len(self.vocab)

    def prob(self, word, prev1, prev2):
        word = word if word in self.vocab else UNK_TOKEN
        prev1 = mapped_context(prev1, self.vocab)
        prev2 = mapped_context(prev2, self.vocab)
        num   = self.trigram_counts.get((prev1, prev2, word), 0) + 1
        denom = self.context_counts.get((prev1, prev2), 0) + self.vocab_size
        return num / denom


def compute_full_perplexity(model, test_lists, model_type="unigram"):
    """Use the same evaluator for smoothed and unsmoothed models."""
    return calculate_perplexity(model, test_lists, model_type)


def task3(train_df, test_df, vocab):
    print("=" * 65)
    print("TASK 3 - LAPLACE SMOOTHING")
    print("=" * 65)

    train_lists = train_df["tokens"].tolist()
    test_lists  = test_df["tokens"].tolist()
    test_unk    = [apply_unk(tokens, vocab) for tokens in test_lists]

    uni_s = UnigramLaplace()
    bi_s = BigramLaplace()
    tri_s = TrigramLaplace()
    for model in (uni_s, bi_s, tri_s):
        model.train(train_lists, vocab)

    uni_pp = compute_full_perplexity(uni_s, test_unk, "unigram")
    bi_pp  = compute_full_perplexity(bi_s,  test_unk, "bigram")
    tri_pp = compute_full_perplexity(tri_s, test_unk, "trigram")

    # Interesting result coming up - after smoothing the unigram model ends up
    # with the LOWEST perplexity, even though it uses no context at all.
    # That's because Laplace smoothing hits higher-order models harder:
    # there are astronomically more possible trigrams than unigrams, so
    # adding 1 to every possible trigram dilutes the probability mass more.
    # Interesting result - the unigram model ends up with the lowest
    # smoothed perplexity even though it uses no context. Laplace smoothing
    # hits higher-order models much harder because there are exponentially
    # more possible trigrams than unigrams to spread probability over.
    smooth_perps = [uni_pp, bi_pp, tri_pp]
    labels       = ["Unigram", "Bigram", "Trigram"]

    total_test_tokens = sum(len(t) for t in test_lists)
    print("  Vocabulary V = {:,} + 1 (UNK) = {:,}".format(
        len(vocab), len(vocab) + 1))
    print("  Full perplexity evaluated over all {:,} test tokens:".format(
        total_test_tokens))
    print("  {:<12}  {:>18}".format("Model", "Full PP (Laplace)"))
    print("  " + "-" * 34)
    for lbl, pp in zip(labels, smooth_perps):
        print("  {:<12}  {:>18.2f}".format(lbl, pp))
    print()

    # Compare full scores on the same test positions. Infinity has no bar height.
    raw_models = [UnigramModel(), BigramModel(), TrigramModel()]
    comparison_labels = []
    comparison_values = []
    for name, model, smooth_pp in zip(labels, raw_models, smooth_perps):
        model.train(train_lists)
        raw_pp = calculate_perplexity(model, test_unk, name.lower())
        comparison_labels.extend([name + "\nRaw", name + "\nLaplace"])
        comparison_values.extend([raw_pp, smooth_pp])
    _bar_chart(comparison_labels, comparison_values,
               "Full-test perplexity before and after smoothing",
               "task3_smoothing_comparison.png")

    return (uni_s, bi_s, tri_s), smooth_perps


# Task 4: Combine probabilities before taking logarithms.

def interpolated_prob(word, context, uni_model, bi_model, tri_model):
    """
    P_interp = LAMBDA_UNI * P1(w)
             + LAMBDA_BI  * P2(w | context[-1])
             + LAMBDA_TRI * P3(w | context[-2], context[-1])

    context always contains exactly 2 tokens because evaluation sentences are
    padded with two SENT_START tokens, so all three components are active for
    every word and the weights already sum to 1 without renormalization.
    """
    if len(context) != 2:
        raise ValueError("Interpolation requires two context tokens, including padding.")
    p_uni = uni_model.prob(word)
    p_bi  = bi_model.prob(word, context[-1])
    p_tri = tri_model.prob(word, context[-2], context[-1])
    return LAMBDA_UNI * p_uni + LAMBDA_BI * p_bi + LAMBDA_TRI * p_tri


def compute_interpolated_perplexity(uni_model, bi_model, tri_model, test_lists):
    """
    Evaluate the interpolated model on all test tokens.
    Each sentence is padded with two SENT_START tokens so every word has a
    full two-token context for the trigram component.
    """
    log_sum = 0.0
    N       = 0

    for tokens in test_lists:
        padded = [SENT_START, SENT_START] + tokens
        for i in range(2, len(padded)):
            context = padded[i - 2 : i]
            p = interpolated_prob(padded[i], context,
                                  uni_model, bi_model, tri_model)
            if p <= 0:
                return math.inf
            log_sum += math.log(p)
            N += 1

    return math.exp(-log_sum / N) if N else math.inf


def task4(uni_s, bi_s, tri_s, test_df, vocab, smooth_perps):
    print("=" * 65)
    print("TASK 4 - LINEAR INTERPOLATION")
    print("=" * 65)

    test_lists = test_df["tokens"].tolist()
    test_unk   = [apply_unk(tokens, vocab) for tokens in test_lists]

    interp_pp = compute_interpolated_perplexity(uni_s, bi_s, tri_s, test_unk)
    # The interpolation should beat all individual smoothed models.
    # Even with fixed weights, combining three context lengths gives
    # the model more signal than any single approach alone.

    all_labels = ["Unigram\n(Laplace)", "Bigram\n(Laplace)",
                  "Trigram\n(Laplace)", "Interpolated"]
    all_perps  = list(smooth_perps) + [interp_pp]

    print("  Weights (assignment order): unigram={}, bigram={}, trigram={}".format(
        LAMBDA_UNI, LAMBDA_BI, LAMBDA_TRI))
    print("  Sum = {:.1f}\n".format(LAMBDA_UNI + LAMBDA_BI + LAMBDA_TRI))
    print("  {:<26}  {:>12}".format("Model", "Perplexity"))
    print("  " + "-" * 42)
    for lbl, pp in zip(all_labels, all_perps):
        print("  {:<26}  {:>12.2f}".format(lbl.replace("\n", " "), pp))
    print()

    _bar_chart(
        all_labels,
        all_perps,
        "Interpolated Model vs. Smoothed Individual Models\n"
        "(unigram={}, bigram={}, trigram={})".format(LAMBDA_UNI, LAMBDA_BI, LAMBDA_TRI),
        "task4_interpolation.png")

    return interp_pp




# Run all four tasks.

if __name__ == "__main__":
    if (min(LAMBDA_UNI, LAMBDA_BI, LAMBDA_TRI) < 0
            or not math.isclose(LAMBDA_UNI + LAMBDA_BI + LAMBDA_TRI, 1.0)):
        raise ValueError("Interpolation weights must be nonnegative and sum to one.")
    df = load_data(DATASET_PATH)
    df = preprocess(df)

    unigrams, bigrams, trigrams = task1(df)

    (uni, bi, tri), (train_df, test_df), vocab, seen_perps = task2(df)

    (uni_s, bi_s, tri_s), smooth_perps = task3(train_df, test_df, vocab)

    interp_pp = task4(uni_s, bi_s, tri_s, test_df, vocab, smooth_perps)

    print("All tasks complete. Plots saved to: {}".format(SAVE_DIR))
