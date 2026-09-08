"""
Nish M Patel
ODU CS MS - 01276762
NLP Assignment 3 - Word Representations and Embeddings
Run python main.py to generate all results and save figure plots.
"""

import os
import re
import math
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

plt.rcParams.update({
    "text.color": "black", "axes.labelcolor": "black",
    "axes.edgecolor": "black", "xtick.color": "black",
    "ytick.color": "black", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})

RANDOM_SEED   = 42
WINDOW_SIZE   = 5
EMBED_DIM     = 50
LEARNING_RATE = 0.025
EPOCHS        = 3
NEG_SAMPLES   = 5
VOCAB_SIZE    = 3000   # top-N words kept; limits PPMI matrix to a tractable size
W2V_MAX_DOCS  = 250    # number of transcripts used for Word2Vec training

TRANSCRIPTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transcripts.csv")
SAVE_DIR         = os.path.dirname(os.path.abspath(__file__))

# Word pairs spanning technology, environment, AI, and education themes
WORD_PAIRS = [
    ("technology", "innovation"),
    ("global",     "climate"),
    ("future",     "artificial"),
    ("education",  "learning"),
]

# Derived from the NLTK English stopwords corpus (https://gist.github.com/sebleier/554280),
# extended with high-frequency content-light words common in spoken TED Talk transcripts.
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "that", "this",
    "these", "those", "it", "its", "i", "you", "he", "she", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "our", "their",
    "what", "which", "who", "when", "where", "how", "why", "all", "each",
    "both", "few", "more", "most", "other", "some", "such", "than", "too",
    "very", "just", "so", "if", "as", "not", "no", "nor", "up", "out",
    "about", "into", "through", "during", "before", "after", "above",
    "then", "once", "here", "there", "any", "same", "like", "also", "one",
    "two", "get", "got", "go", "going", "know", "think", "say", "said",
    "want", "see", "make", "made", "come", "now", "back", "way", "even",
    "well", "really", "actually", "right", "because", "something", "people",
    "much", "many", "little", "new", "good", "big", "time", "year",
}


def cosine_similarity(v1, v2):
    """cos(v1, v2) - returns 0 when either vector is the zero vector."""
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


# Part 1: Data Preprocessing.

def load_and_preprocess():
    print("=" * 65)
    print("PART 1 - DATA PREPROCESSING")
    print("=" * 65)

    df          = pd.read_csv(TRANSCRIPTS_PATH)
    transcripts = df["transcript"].dropna().tolist()
    print("  Loaded {:,} TED Talk transcripts".format(len(transcripts)))

    # Clean each transcript and tokenise into a list of words
    corpus = []
    for transcript in transcripts:
        text   = transcript.lower()
        text   = re.sub(r"[^a-z\s]", " ", text)   # remove all non-alpha characters
        tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
        corpus.append(tokens)

    all_tokens = [t for doc in corpus for t in doc]
    freq       = Counter(all_tokens)

    print("  Total tokens (with repeats) : {:,}".format(len(all_tokens)))
    print("  Unique tokens before pruning: {:,}".format(len(freq)))

    # Keep only the VOCAB_SIZE most frequent words; rarer words add noise
    vocab_words = [w for w, _ in freq.most_common(VOCAB_SIZE)]
    word2idx    = {w: i for i, w in enumerate(vocab_words)}

    filtered    = [[w for w in doc if w in word2idx] for doc in corpus]
    kept        = sum(len(d) for d in filtered)

    print("  Vocabulary kept (top {:,})   : {:,}".format(VOCAB_SIZE, len(word2idx)))
    print("  Tokens in filtered corpus   : {:,}".format(kept))

    missing = [w for pair in WORD_PAIRS for w in pair if w not in word2idx]
    if missing:
        print("  WARNING - words not in vocab: {}".format(missing))
    else:
        print("  All word-pair words confirmed in vocabulary.")
    print()

    return filtered, word2idx


# Part 2A: Skip-Gram Word2Vec from Scratch.

class SkipGram:
    """Skip-Gram Word2Vec trained with negative sampling (W1 = target embeddings)."""

    def __init__(self, vocab_size, embed_dim, seed=RANDOM_SEED):
        rng     = np.random.default_rng(seed)
        self.W1 = (rng.random((vocab_size, embed_dim)) - 0.5) / embed_dim
        self.W2 = np.zeros((vocab_size, embed_dim))
        self.V  = vocab_size
        self.d  = embed_dim

    def _sigmoid(self, x):
        # Clamp to [-30, 30] before exp to prevent numerical overflow
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))

    def train_pair(self, target_idx, ctx_idx, neg_indices, lr):
        h      = self.W1[target_idx]
        grad_h = np.zeros(self.d)

        # Positive update: push context embedding closer to target
        score  = np.dot(self.W2[ctx_idx], h)
        sig    = self._sigmoid(score)
        err    = 1.0 - sig
        grad_h += err * self.W2[ctx_idx]
        self.W2[ctx_idx] += lr * err * h
        loss   = -math.log(sig + 1e-10)

        # Negative updates: push noise-word embeddings away from target
        for neg_idx in neg_indices:
            if neg_idx == ctx_idx:
                continue
            score_n  = np.dot(self.W2[neg_idx], h)
            sig_n    = self._sigmoid(score_n)
            grad_h  += -sig_n * self.W2[neg_idx]
            self.W2[neg_idx] += lr * (-sig_n) * h
            loss    += -math.log(1.0 - sig_n + 1e-10)

        self.W1[target_idx] += lr * grad_h
        return loss

    def get_vector(self, word_idx):
        return self.W1[word_idx]


def train_skipgram(filtered_corpus, word2idx):
    print("=" * 65)
    print("PART 2A - SKIP-GRAM WORD2VEC FROM SCRATCH")
    print("=" * 65)

    V   = len(word2idx)
    rng = random.Random(RANDOM_SEED)

    # Build context-target index pairs from the training subset
    subset = filtered_corpus[:W2V_MAX_DOCS]
    pairs  = []
    for doc in subset:
        idxs = [word2idx[w] for w in doc]
        n    = len(idxs)
        for i, target in enumerate(idxs):
            lo = max(0, i - WINDOW_SIZE)
            hi = min(n, i + WINDOW_SIZE + 1)
            for j in range(lo, hi):
                if j != i:
                    pairs.append((target, idxs[j]))

    print("  Documents used for training : {:,}".format(len(subset)))
    print("  Context-target pairs        : {:,}".format(len(pairs)))
    print("  Vocab: {:,}  |  Embed dim: {}  |  Window: {}  |  Neg samples: {}".format(
        V, EMBED_DIM, WINDOW_SIZE, NEG_SAMPLES))

    model = SkipGram(V, EMBED_DIM)

    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(pairs)
        total_loss = 0.0
        lr         = LEARNING_RATE * (1.0 - (epoch - 1) / EPOCHS)  # linear lr decay
        # Pre-generate all negative samples for the epoch to avoid repeated rng calls
        neg_buf = [rng.randrange(V) for _ in range(len(pairs) * NEG_SAMPLES)]
        buf_idx = 0
        for target_idx, ctx_idx in pairs:
            negs     = neg_buf[buf_idx : buf_idx + NEG_SAMPLES]
            buf_idx += NEG_SAMPLES
            total_loss += model.train_pair(target_idx, ctx_idx, negs, lr)
        print("  Epoch {:>2}/{} | lr: {:.4f} | avg loss: {:.4f}".format(
            epoch, EPOCHS, lr, total_loss / len(pairs)))

    print("  Training complete.\n")
    return model


# Part 2B: Positive Pointwise Mutual Information (PPMI).

def build_ppmi(filtered_corpus, word2idx):
    print("=" * 65)
    print("PART 2B - POSITIVE POINTWISE MUTUAL INFORMATION (PPMI)")
    print("=" * 65)

    V    = len(word2idx)
    cooc = np.zeros((V, V), dtype=np.float32)

    print("  Building co-occurrence matrix"
          " (window={}, {:,} docs)...".format(WINDOW_SIZE, len(filtered_corpus)))
    for doc in filtered_corpus:
        idxs = [word2idx[w] for w in doc]
        n    = len(idxs)
        for i, target in enumerate(idxs):
            lo  = max(0, i - WINDOW_SIZE)
            hi  = min(n, i + WINDOW_SIZE + 1)
            ctx = [idxs[j] for j in range(lo, hi) if j != i]
            if ctx:
                np.add.at(cooc, (target, ctx), 1.0)

    total   = cooc.sum()
    row_sum = cooc.sum(axis=1, keepdims=True) + 1e-10
    col_sum = cooc.sum(axis=0, keepdims=True) + 1e-10

    # PMI(w, c) = log[ P(w,c) / (P(w) * P(c)) ]; zero out where co-occurrence is zero
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cooc * total) / (row_sum * col_sum))
    pmi[cooc == 0] = 0.0

    # Positive PMI — floor negative values at zero (unreliable with finite data)
    ppmi    = np.maximum(pmi, 0.0)
    nonzero = int((ppmi > 0).sum())
    print("  PPMI matrix shape : {}".format(ppmi.shape))
    print("  Non-zero entries  : {:,}  ({:.1f}% of matrix)\n".format(
        nonzero, 100.0 * nonzero / (V * V)))
    return ppmi


# Part 2C: TF-IDF from Scratch.

def build_tfidf(filtered_corpus, word2idx):
    print("=" * 65)
    print("PART 2C - TF-IDF FROM SCRATCH")
    print("=" * 65)

    V = len(word2idx)
    N = len(filtered_corpus)

    # Document frequency: how many talks contain each word
    df = np.zeros(V, dtype=np.float32)
    for doc in filtered_corpus:
        for w in set(doc):
            df[word2idx[w]] += 1.0

    # Smoothed IDF: log((N+1)/(df+1)) + 1 avoids log(0) for words in all docs
    idf = np.log((N + 1.0) / (df + 1.0)) + 1.0

    # tfidf_matrix[word_idx, doc_idx] = normalised TF * IDF
    print("  Building TF-IDF matrix (vocab={:,}, docs={:,})...".format(V, N))
    tfidf_matrix = np.zeros((V, N), dtype=np.float32)
    for d_idx, doc in enumerate(filtered_corpus):
        if not doc:
            continue
        counts = Counter(doc)
        total  = sum(counts.values())
        for w, cnt in counts.items():
            tf = cnt / total
            tfidf_matrix[word2idx[w], d_idx] = tf * idf[word2idx[w]]

    print("  TF-IDF matrix shape : {} (vocab x docs)".format(tfidf_matrix.shape))
    print("  Done.\n")
    return tfidf_matrix


# Part 3: Word Pair Similarity Comparison.

def compute_similarities(w2v_model, ppmi_matrix, tfidf_matrix, word2idx):
    print("=" * 65)
    print("PART 3 - WORD PAIR SIMILARITY COMPARISON")
    print("=" * 65)

    print("  {:<30} {:>10} {:>10} {:>10}".format("Pair", "Word2Vec", "PPMI", "TF-IDF"))
    print("  " + "-" * 64)

    results = {"word2vec": {}, "ppmi": {}, "tfidf": {}}

    for w1, w2 in WORD_PAIRS:
        label = "({}, {})".format(w1, w2)
        if w1 not in word2idx or w2 not in word2idx:
            print("  {:<30}  [skipped - word not in vocabulary]".format(label))
            for key in results:
                results[key][label] = 0.0
            continue

        i1, i2 = word2idx[w1], word2idx[w2]

        # Cosine similarity on target embeddings (W1 rows) for Word2Vec
        sim_w2v   = cosine_similarity(w2v_model.get_vector(i1),
                                      w2v_model.get_vector(i2))
        # PPMI row vectors represent co-occurrence context for each word
        sim_ppmi  = cosine_similarity(ppmi_matrix[i1],  ppmi_matrix[i2])
        # TF-IDF row vectors represent per-document importance distributions
        sim_tfidf = cosine_similarity(tfidf_matrix[i1], tfidf_matrix[i2])

        results["word2vec"][label] = round(sim_w2v,   4)
        results["ppmi"][label]     = round(sim_ppmi,  4)
        results["tfidf"][label]    = round(sim_tfidf, 4)

        print("  {:<30} {:>10.4f} {:>10.4f} {:>10.4f}".format(
            label, sim_w2v, sim_ppmi, sim_tfidf))

    print()
    return results


# Part 4: Heatmap Visualization.

def task4_visualization(w2v_model, ppmi_matrix, tfidf_matrix, word2idx):
    print("=" * 65)
    print("PART 4 - HEATMAP VISUALIZATION")
    print("=" * 65)

    # Collect unique words from WORD_PAIRS that are in vocabulary
    words = []
    for w1, w2 in WORD_PAIRS:
        for w in (w1, w2):
            if w in word2idx and w not in words:
                words.append(w)
    print("  Words on heatmap axes: {}".format(words))

    n = len(words)

    # Build N x N pairwise similarity matrix for each model
    mat_w2v   = np.zeros((n, n))
    mat_ppmi  = np.zeros((n, n))
    mat_tfidf = np.zeros((n, n))
    for i, w1 in enumerate(words):
        for j, w2 in enumerate(words):
            mat_w2v[i, j]   = cosine_similarity(w2v_model.get_vector(word2idx[w1]),
                                                 w2v_model.get_vector(word2idx[w2]))
            mat_ppmi[i, j]  = cosine_similarity(ppmi_matrix[word2idx[w1]],
                                                 ppmi_matrix[word2idx[w2]])
            mat_tfidf[i, j] = cosine_similarity(tfidf_matrix[word2idx[w1]],
                                                 tfidf_matrix[word2idx[w2]])

    # One heatmap per model
    for matrix, model_name, filename in [
        (mat_w2v,   "Skip-Gram Word2Vec", "task4_word2vec_heatmap.png"),
        (mat_ppmi,  "PPMI",               "task4_ppmi_heatmap.png"),
        (mat_tfidf, "TF-IDF",             "task4_tfidf_heatmap.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 7))
        sns.heatmap(
            matrix, annot=True, fmt=".3f", cmap="YlOrRd",
            xticklabels=words, yticklabels=words,
            vmin=0, vmax=1, linewidths=0.6, linecolor="white",
            ax=ax, cbar_kws={"label": "Cosine Similarity"},
        )
        ax.set_title("{} - Pairwise Word Similarity".format(model_name),
                     fontsize=13, fontweight="bold", pad=14)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=10)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
        plt.tight_layout()
        out = os.path.join(SAVE_DIR, filename)
        plt.savefig(out, dpi=180, bbox_inches="tight")
        plt.close()
        print("  Plot saved: {}".format(out))

    # Grouped bar chart comparing all three models across each word pair
    pair_labels  = []
    w2v_scores   = []
    ppmi_scores  = []
    tfidf_scores = []
    for w1, w2 in WORD_PAIRS:
        if w1 not in word2idx or w2 not in word2idx:
            continue
        pair_labels.append("({},\n{})".format(w1, w2))
        i1, i2 = word2idx[w1], word2idx[w2]
        w2v_scores.append(cosine_similarity(w2v_model.get_vector(i1),
                                             w2v_model.get_vector(i2)))
        ppmi_scores.append(cosine_similarity(ppmi_matrix[i1],  ppmi_matrix[i2]))
        tfidf_scores.append(cosine_similarity(tfidf_matrix[i1], tfidf_matrix[i2]))

    x      = np.arange(len(pair_labels))
    width  = 0.25
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (scores, label, color) in enumerate(zip(
            [w2v_scores, ppmi_scores, tfidf_scores],
            ["Word2Vec", "PPMI", "TF-IDF"], colors)):
        offset = (i - 1) * width
        bars   = ax.bar(x + offset, scores, width,
                        label=label, color=color, edgecolor="black", linewidth=0.5)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.015,
                    "{:.3f}".format(bar.get_height()),
                    ha="center", fontsize=8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels, fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Cosine Similarity")
    ax.set_title("Word Pair Similarity Across All Three Models",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    out = os.path.join(SAVE_DIR, "task4_model_comparison.png")
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(out))
    print()


# Run all four parts.

if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    filtered_corpus, word2idx = load_and_preprocess()

    w2v_model    = train_skipgram(filtered_corpus, word2idx)

    ppmi_matrix  = build_ppmi(filtered_corpus, word2idx)

    tfidf_matrix = build_tfidf(filtered_corpus, word2idx)

    results = compute_similarities(w2v_model, ppmi_matrix, tfidf_matrix, word2idx)

    task4_visualization(w2v_model, ppmi_matrix, tfidf_matrix, word2idx)

    print("All parts complete. Plots saved to: {}".format(SAVE_DIR))
