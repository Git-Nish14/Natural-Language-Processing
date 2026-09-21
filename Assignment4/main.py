"""
Nish M Patel
ODU CS MS - 01276762
NLP Assignment 4 - Neural Networks and Neural Language Modeling
Run python main.py to generate all results and save figure plots.
"""

import os
import re
import math
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from collections import Counter

for _pkg in ("stopwords", "punkt", "punkt_tab"):
    nltk.download(_pkg, quiet=True)
from nltk.corpus import stopwords as nltk_stops
from nltk.tokenize import word_tokenize

plt.rcParams.update({
    "text.color": "black", "axes.labelcolor": "black",
    "axes.edgecolor": "black", "xtick.color": "black",
    "ytick.color": "black", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})

RANDOM_SEED = 42

SAVE_DIR   = os.path.dirname(os.path.abspath(__file__))
SPAM_PATH  = os.path.join(SAVE_DIR, "ham-spam.csv")
WIKI_DIR   = os.path.join(SAVE_DIR, "wikitext-2-v1", "wikitext-2")
WIKI_URL   = "https://wikitext.smerity.com/wikitext-2-v1.zip"
GLOVE_FILE = os.path.join(SAVE_DIR, "glove.6B.50d.txt")
GLOVE_URL  = "https://nlp.stanford.edu/data/glove.6B.zip"

# Program 1 hyperparameters
HIDDEN_P1  = 128
DROPOUT_P1 = 0.5
EPOCHS_P1  = 30
LR_LIST    = [0.001, 0.01]   # experiment with both learning rates as required

# Program 2 hyperparameters — required values kept exactly as specified
VOCAB_SIZE    = 1500     # implementation choice; assignment does not fix vocab size
EMBED_DIM     = 50
HIDDEN_P2     = 128
CONTEXT_SIZE  = 3
LR_P2         = 0.01
BATCH_SIZE    = 64
EPOCHS_P2     = 10
MAX_TOKENS_P2 = 60_000   # capped for NumPy runtime; assignment allows "adjust based on training time"

STOP_WORDS = set(nltk_stops.words("english"))


# Shared activation helpers.

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def relu(x):
    return np.maximum(0.0, x)


def relu_grad(x):
    # Derivative of ReLU: 1 where input > 0, else 0
    return (x > 0).astype(float)


def softmax(x):
    # Row-wise softmax with max subtraction for numerical stability
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def binary_cross_entropy(pred, true):
    eps = 1e-10
    return -np.mean(true * np.log(pred + eps) + (1 - true) * np.log(1 - pred + eps))



# PROGRAM 1: SPAM DETECTION USING WORD EMBEDDINGS

# Task 1: Preprocessing.

def load_spam_data():
    print("=" * 65)
    print("PROGRAM 1 - SPAM DETECTION USING WORD EMBEDDINGS")
    print("=" * 65)
    print("\nTask 1: Preprocessing")
    print("-" * 40)

    df = pd.read_csv(SPAM_PATH, encoding="latin-1")
    df.columns = [c.lower().strip() for c in df.columns]

    # Detect label and text columns across common dataset formats
    label_col = next((c for c in df.columns if c in
                      ("label", "v1", "class", "category", "spam", "type", "isspam")), None)
    text_col  = next((c for c in df.columns if c in
                      ("text", "v2", "message", "email", "body", "sms")), None)

    df = df[[label_col, text_col]].rename(columns={label_col: "label", text_col: "text"})

    # Map string labels to integers if needed
    if df["label"].dtype == object:
        df["label"] = df["label"].str.lower().map({"ham": 0, "spam": 1})

    df.dropna(inplace=True)
    df["label"] = df["label"].astype(int)
    print("  Loaded {:,} emails  |  spam: {:,}  |  ham: {:,}".format(
        len(df), df["label"].sum(), (df["label"] == 0).sum()))
    return df


def load_glove():
    # Download GloVe 6B zip from Stanford on first run, extract only the 50d file
    if not os.path.exists(GLOVE_FILE):
        zip_path = os.path.join(SAVE_DIR, "glove.6B.zip")
        print("  Downloading GloVe 6B from Stanford (~822 MB, one-time download)...")
        urllib.request.urlretrieve(GLOVE_URL, zip_path)
        print("  Extracting glove.6B.50d.txt...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract("glove.6B.50d.txt", SAVE_DIR)
        os.remove(zip_path)
        print("  GloVe extracted and cached.")

    print("  Loading GloVe 50d vectors from file...")
    glove = {}
    with open(GLOVE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split()
            glove[parts[0]] = np.array(parts[1:], dtype=np.float32)
    print("  GloVe loaded. Vocab: {:,} words, dim: 50".format(len(glove)))
    return glove


def email_to_vec(text, glove):
    # NLTK word_tokenize handles punctuation and contractions correctly
    tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
    # Remove stopwords; keep only tokens present in GloVe
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    vecs   = [glove[t] for t in tokens if t in glove]   # dict lookup for loaded GloVe
    # Zero vector for emails where no token has a GloVe entry
    return np.mean(vecs, axis=0) if vecs else np.zeros(50)


def vectorise_emails(df, glove):
    X = np.stack([email_to_vec(txt, glove) for txt in df["text"]])
    y = df["label"].values.astype(float)
    print("  Feature matrix shape: {}".format(X.shape))
    return X, y


# Tasks 2 and 3: Neural Network Design, Backpropagation and Training.

class SpamNet:
    """Two-layer MLP: input -> hidden(ReLU, dropout) -> output(sigmoid)."""

    def __init__(self, input_dim, hidden_dim, lr, dropout_rate):
        rng = np.random.default_rng(RANDOM_SEED)
        # He initialisation: variance = 2/fan_in, well-suited for ReLU activations
        self.W1 = rng.normal(0, np.sqrt(2.0 / input_dim),  (input_dim,  hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden_dim), (hidden_dim, 1))
        self.b2 = np.zeros(1)
        self.lr      = lr
        self.dropout = dropout_rate
        # Adam first and second moment estimates initialised to zero
        self.m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.t = 0

    def _params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, X, training=True):
        z1 = X @ self.W1 + self.b1
        a1 = relu(z1)
        # Inverted dropout: scale kept units so test-time inference needs no change
        mask = np.ones_like(a1)
        if training and self.dropout > 0:
            mask = (np.random.rand(*a1.shape) > self.dropout) / (1.0 - self.dropout)
            a1   = a1 * mask
        z2     = a1 @ self.W2 + self.b2
        output = sigmoid(z2)
        return output, (X, z1, a1, mask)

    def backward(self, y, output, cache):
        X, z1, a1, mask = cache
        n   = X.shape[0]
        # Combined gradient of binary cross-entropy + sigmoid simplifies to (pred - true)/n
        dz2 = (output - y.reshape(-1, 1)) / n
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = (dz2 @ self.W2.T) * mask   # propagate dropout mask through backpass
        dz1 = da1 * relu_grad(z1)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def adam_update(self, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for key, param in [("W1", self.W1), ("b1", self.b1),
                            ("W2", self.W2), ("b2", self.b2)]:
            g = grads[key]
            self.m[key] = b1 * self.m[key] + (1 - b1) * g
            self.v[key] = b2 * self.v[key] + (1 - b2) * g ** 2
            m_hat = self.m[key] / (1 - b1 ** self.t)
            v_hat = self.v[key] / (1 - b2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, X):
        out, _ = self.forward(X, training=False)
        return (out.flatten() >= 0.5).astype(int)


def train_spam(X_train, y_train, X_eval, y_eval, lr, eval_label="val acc"):
    """Train one SpamNet with the given learning rate, return model and loss history."""
    model  = SpamNet(X_train.shape[1], HIDDEN_P1, lr, DROPOUT_P1)
    losses = []
    for epoch in range(1, EPOCHS_P1 + 1):
        out, cache = model.forward(X_train, training=True)
        loss  = binary_cross_entropy(out.flatten(), y_train)
        grads = model.backward(y_train, out, cache)
        model.adam_update(grads)
        losses.append(loss)
        if epoch % 10 == 0 or epoch == 1:
            tr_acc = (model.predict(X_train) == y_train.astype(int)).mean()
            ev_acc = (model.predict(X_eval)  == y_eval.astype(int)).mean()
            print("  [LR={:.4f}] Epoch {:>3}/{} | loss: {:.4f} | "
                  "train acc: {:.3f} | {}: {:.3f}".format(
                      lr, epoch, EPOCHS_P1, loss, tr_acc, eval_label, ev_acc), flush=True)
    return model, losses


# Task 4: Evaluation.

def compute_metrics(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    acc  = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "confusion": np.array([[tn, fp], [fn, tp]])}


def plot_prog1(all_losses, best_metrics, best_lr):
    # LR comparison: loss curves for both learning rates
    fig, ax = plt.subplots(figsize=(9, 4))
    styles = ["-", "--"]
    for (lr, losses), style in zip(all_losses.items(), styles):
        label = "LR = {}{}".format(lr, " (selected)" if lr == best_lr else "")
        ax.plot(range(1, len(losses) + 1), losses, linestyle=style,
                linewidth=1.5, label=label, color="0.2" if lr == best_lr else "0.6")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.set_title("Program 1 - Training Loss: LR Comparison", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(SAVE_DIR, "prog1_loss.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(out))

    # Confusion matrix + metrics bar chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.heatmap(best_metrics["confusion"], annot=True, fmt="d", cmap="Blues",
                xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"],
                ax=axes[0], cbar=False, linewidths=0.5)
    axes[0].set_title("Confusion Matrix (LR={})".format(best_lr), fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    names  = ["Accuracy", "Precision", "Recall", "F1"]
    values = [best_metrics[k] for k in ("accuracy", "precision", "recall", "f1")]
    bars   = axes[1].bar(names, values, color="0.65", edgecolor="black", width=0.5)
    for bar, val in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     val + 0.012, "{:.3f}".format(val), ha="center", fontsize=10)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title("Test Set Metrics (LR={})".format(best_lr), fontweight="bold")
    axes[1].set_ylabel("Score")
    plt.suptitle("Program 1 - Evaluation Results", fontweight="bold", fontsize=13)
    plt.tight_layout()
    out = os.path.join(SAVE_DIR, "prog1_evaluation.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(out))



# PROGRAM 2: LANGUAGE MODELING WITH WIKITEXT-2


# Task 1: Dataset Preparation.

def _wiki_dir():
    """Return the directory containing wiki.*.tokens, handling both extraction layouts."""
    # The smerity zip may extract to wikitext-2-v1/wikitext-2/ or just wikitext-2/
    candidates = [
        os.path.join(SAVE_DIR, "wikitext-2-v1", "wikitext-2"),
        os.path.join(SAVE_DIR, "wikitext-2"),
    ]
    for d in candidates:
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "wiki.train.tokens")):
            return d
    return candidates[0]   # default; download will create this


def download_wikitext2():
    if _wiki_dir() != os.path.join(SAVE_DIR, "wikitext-2-v1", "wikitext-2") or \
       os.path.isdir(_wiki_dir()):
        if os.path.exists(os.path.join(_wiki_dir(), "wiki.train.tokens")):
            return
    print("  Downloading WikiText-2 (~4 MB)...")
    zip_path = os.path.join(SAVE_DIR, "wikitext-2-v1.zip")
    urllib.request.urlretrieve(WIKI_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(SAVE_DIR)
    os.remove(zip_path)
    print("  WikiText-2 downloaded and extracted.")


def load_wikitext2():
    download_wikitext2()
    wiki_dir = _wiki_dir()

    def read_and_clean(filename):
        path = os.path.join(wiki_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        # Lowercase and remove all non-alphabetic characters (punctuation removal)
        text = text.lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        return [t for t in text.split() if len(t) > 0]

    # Combine train and test token files, cap for practical NumPy runtime, then 80/20 split
    all_tokens = read_and_clean("wiki.train.tokens") + read_and_clean("wiki.test.tokens")
    all_tokens = all_tokens[:MAX_TOKENS_P2]
    split      = int(0.8 * len(all_tokens))
    # Split before building context windows to prevent data leakage
    train_tok  = all_tokens[:split]
    test_tok   = all_tokens[split:]
    return train_tok, test_tok


def build_vocab(train_tokens):
    # Vocabulary built from training tokens only; test words map to <UNK>
    freq = Counter(train_tokens)
    top  = [w for w, _ in freq.most_common(VOCAB_SIZE - 1)]
    word2idx = {"<UNK>": 0}
    for i, w in enumerate(top, 1):
        word2idx[w] = i
    idx2word = {i: w for w, i in word2idx.items()}
    print("  Vocabulary: {:,} words (top {} from training + UNK)".format(
        len(word2idx), VOCAB_SIZE - 1))
    return word2idx, idx2word


def make_ngram_pairs(tokens, word2idx):
    # Map tokens to indices; unknown words receive index 0 (<UNK>)
    idxs = [word2idx.get(t, 0) for t in tokens]
    X = np.array([idxs[i - CONTEXT_SIZE : i]
                  for i in range(CONTEXT_SIZE, len(idxs))], dtype=np.int32)
    y = np.array(idxs[CONTEXT_SIZE:], dtype=np.int32)
    return X, y


# Task 2 and 3: Neural Network and Training.

class LangNet:
    """Feedforward LM: embed 3 context words, concat, hidden(ReLU), softmax output.

    The embedding lookup E[w] is mathematically equivalent to multiplying a one-hot
    vector of size vocab_size by the embedding matrix E (vocab_size x embed_dim).
    Indexing directly into E is used for efficiency.
    """

    def __init__(self, vocab_size, embed_dim, hidden_dim, context_size, lr):
        rng    = np.random.default_rng(RANDOM_SEED)
        fan_in = context_size * embed_dim
        self.E  = rng.normal(0, 0.1, (vocab_size, embed_dim))
        self.W1 = rng.normal(0, np.sqrt(2.0 / fan_in),     (fan_in,     hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden_dim), (hidden_dim, vocab_size))
        self.b2 = np.zeros(vocab_size)
        self.lr           = lr
        self.embed_dim    = embed_dim
        self.context_size = context_size
        self.vocab_size   = vocab_size

    def forward(self, ctx_batch):
        # ctx_batch: (batch, context_size) int indices
        embeds = self.E[ctx_batch]                       # (batch, ctx, embed)
        x      = embeds.reshape(ctx_batch.shape[0], -1) # (batch, ctx*embed) — concatenated
        z1     = x @ self.W1 + self.b1                  # (batch, hidden)
        a1     = relu(z1)
        z2     = a1 @ self.W2 + self.b2                 # (batch, vocab)
        probs  = softmax(z2)
        return probs, (ctx_batch, x, z1, a1)

    def sgd_update(self, probs, targets, cache):
        ctx_batch, x, z1, a1 = cache
        n = probs.shape[0]

        # Gradient of cross-entropy + softmax: probs - one_hot(target)
        dz2 = probs.copy()
        dz2[np.arange(n), targets] -= 1.0
        dz2 /= n

        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_grad(z1)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)

        # Embedding gradient mapped back to per-word rows
        dx       = dz1 @ self.W1.T
        d_embeds = dx.reshape(n, self.context_size, self.embed_dim)
        # np.add.at accumulates gradients correctly when the same word appears twice
        np.add.at(self.E, ctx_batch.reshape(-1),
                  -self.lr * d_embeds.reshape(-1, self.embed_dim))

        # SGD weight updates
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def predict_next(self, context_indices):
        """Return the most probable next word index given a context."""
        ctx   = np.array([context_indices], dtype=np.int32)
        probs, _ = self.forward(ctx)
        return int(np.argmax(probs[0]))


def _batch_nll(model, X, y):
    """Sum of negative log-likelihoods and token count over a dataset."""
    total_nll, total_n = 0.0, 0
    for s in range(0, len(X), BATCH_SIZE):
        Xb = X[s : s + BATCH_SIZE]
        yb = y[s : s + BATCH_SIZE]
        p, _ = model.forward(Xb)
        total_nll += -np.log(p[np.arange(len(yb)), yb] + 1e-10).sum()
        total_n   += len(yb)
    return total_nll, total_n


def compute_perplexity(model, X, y):
    # Perplexity = exp(total NLL / total tokens) — weighted correctly by token count
    total_nll, total_n = _batch_nll(model, X, y)
    return math.exp(total_nll / total_n)


def train_lm(X_train, y_train, X_test, y_test):
    print("\nTask 3: Training")
    print("  Arch: one-hot -> embed({}x{}) -> concat -> {} (ReLU) -> {} (softmax)".format(
        VOCAB_SIZE, EMBED_DIM, HIDDEN_P2, VOCAB_SIZE))
    print("  Optimizer: SGD | LR: {} | Batch: {} | Epochs: {}".format(
        LR_P2, BATCH_SIZE, EPOCHS_P2))

    model        = LangNet(VOCAB_SIZE, EMBED_DIM, HIDDEN_P2, CONTEXT_SIZE, LR_P2)
    n            = len(X_train)
    losses, perps = [], []

    for epoch in range(1, EPOCHS_P2 + 1):
        perm      = np.random.permutation(n)
        X_s, y_s  = X_train[perm], y_train[perm]
        epoch_nll, epoch_n = 0.0, 0

        for s in range(0, n, BATCH_SIZE):
            Xb = X_s[s : s + BATCH_SIZE]
            yb = y_s[s : s + BATCH_SIZE]
            p, cache = model.forward(Xb)
            # Accumulate total NLL weighted by actual token count per batch
            epoch_nll += -np.log(p[np.arange(len(yb)), yb] + 1e-10).sum()
            epoch_n   += len(yb)
            model.sgd_update(p, yb, cache)

        avg_loss = epoch_nll / epoch_n
        pp       = compute_perplexity(model, X_test, y_test)
        losses.append(avg_loss)
        perps.append(pp)
        print("  Epoch {:>2}/{} | avg loss: {:.4f} | test perplexity: {:.2f}".format(
            epoch, EPOCHS_P2, avg_loss, pp), flush=True)

    print("  Training complete.")
    return model, losses, perps


# Task 4: Evaluation and next-word prediction.

def show_predictions(model, X_test, y_test, idx2word, n_examples=5):
    """Print a few next-word predictions from the test set."""
    print("\n  Sample next-word predictions:")
    print("  {:<45} {:<20} {}".format("Context", "Predicted", "Actual"))
    print("  " + "-" * 75)
    for i in range(min(n_examples, len(X_test))):
        ctx_words  = [idx2word.get(int(idx), "<UNK>") for idx in X_test[i]]
        pred_idx   = model.predict_next(list(X_test[i]))
        pred_word  = idx2word.get(pred_idx, "<UNK>")
        true_word  = idx2word.get(int(y_test[i]), "<UNK>")
        print("  {:<45} {:<20} {}".format(
            " ".join(ctx_words), pred_word, true_word))


def plot_prog2(losses, perps):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = range(1, len(losses) + 1)

    axes[0].plot(x, losses, color="0.3", linewidth=1.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Training Loss", fontweight="bold")

    axes[1].plot(x, perps, color="0.3", linewidth=1.5, marker="o", markersize=4)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_title("Test Set Perplexity per Epoch", fontweight="bold")

    plt.suptitle("Program 2 - Language Model Training", fontweight="bold", fontsize=13)
    plt.tight_layout()
    out = os.path.join(SAVE_DIR, "prog2_training.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Plot saved: {}".format(out))


# Run both programs.

if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)

    # Program 1: Spam Detection
    df    = load_spam_data()
    glove = load_glove()
    X, y  = vectorise_emails(df, glove)

    # Outer 80/20 train/test split — test set is held out and never used for LR selection
    idx   = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    X_tr, X_te = X[idx[:split]], X[idx[split:]]
    y_tr, y_te = y[idx[:split]], y[idx[split:]]

    # Inner 80/20 split of training data into train and validation for LR tuning
    val_split  = int(0.8 * len(X_tr))
    idx_tr     = np.random.permutation(len(X_tr))
    X_t, X_val = X_tr[idx_tr[:val_split]], X_tr[idx_tr[val_split:]]
    y_t, y_val = y_tr[idx_tr[:val_split]], y_tr[idx_tr[val_split:]]
    print("  Train: {:,}  |  Val: {:,}  |  Test: {:,} (held out)".format(
        len(X_t), len(X_val), len(X_te)))

    # Task 2: Architecture
    print("\nTask 2: Neural Network Architecture")
    print("  {} -> {} (ReLU, dropout={}) -> 1 (sigmoid)".format(
        X_t.shape[1], HIDDEN_P1, DROPOUT_P1))

    # Task 3: Train with both LRs; select best using validation accuracy only
    print("\nTask 3: Training with LR comparison ({})".format(LR_LIST))
    all_losses = {}
    all_models = {}
    for lr in LR_LIST:
        print("\n  --- LR = {} ---".format(lr))
        m, l = train_spam(X_t, y_t, X_val, y_val, lr)
        all_losses[lr] = l
        all_models[lr] = m

    # Pick best LR on validation set — test set is still untouched at this point
    best_lr = max(all_models, key=lambda lr: (all_models[lr].predict(X_val) ==
                                               y_val.astype(int)).mean())
    print("\n  Best LR = {} (selected on validation set)".format(best_lr))

    # Retrain best LR on full training data (train + val) before final evaluation
    # all_losses keeps the original comparison curves (both on 640 emails) for the plot
    print("  Retraining best LR on full training set...")
    best_model, _ = train_spam(X_tr, y_tr, X_te, y_te, best_lr, eval_label="test acc")

    print("\nTask 4: Evaluation on held-out test set (LR = {})".format(best_lr))
    y_pred  = best_model.predict(X_te)
    metrics = compute_metrics(y_te.astype(int), y_pred)
    print("  Accuracy : {:.4f}".format(metrics["accuracy"]))
    print("  Precision: {:.4f}".format(metrics["precision"]))
    print("  Recall   : {:.4f}".format(metrics["recall"]))
    print("  F1 Score : {:.4f}".format(metrics["f1"]))
    plot_prog1(all_losses, metrics, best_lr)


    # Program 2: Language Modeling
    print("\n" + "=" * 65)
    print("PROGRAM 2 - LANGUAGE MODELING WITH WIKITEXT-2")
    print("=" * 65)
    print("\nTask 1: Dataset Preparation")
    print("-" * 40)

    train_tok, test_tok = load_wikitext2()
    print("  {:,} tokens capped (NumPy runtime) | 80/20 split applied".format(MAX_TOKENS_P2))
    print("  Train tokens: {:,}  |  Test tokens: {:,}".format(
        len(train_tok), len(test_tok)))

    # Build vocab from training tokens only; test words map to <UNK>
    word2idx, idx2word = build_vocab(train_tok)

    X_tr2, y_tr2 = make_ngram_pairs(train_tok, word2idx)
    X_te2, y_te2 = make_ngram_pairs(test_tok,  word2idx)
    print("  Train pairs: {:,}  |  Test pairs: {:,}".format(len(X_tr2), len(X_te2)))

    print("\nTask 2: Neural Network Architecture")
    print("  one-hot(vocab={}) -> embed({}) -> concat({}) -> {}(ReLU) -> {}(softmax)".format(
        VOCAB_SIZE, EMBED_DIM, CONTEXT_SIZE * EMBED_DIM, HIDDEN_P2, VOCAB_SIZE))

    model_p2, losses_p2, perps_p2 = train_lm(X_tr2, y_tr2, X_te2, y_te2)

    print("\nTask 4: Evaluation")
    final_pp = compute_perplexity(model_p2, X_te2, y_te2)
    print("  Final test perplexity: {:.2f}".format(final_pp))
    show_predictions(model_p2, X_te2, y_te2, idx2word)
    plot_prog2(losses_p2, perps_p2)

    print("\nAll tasks complete. Plots saved to: {}".format(SAVE_DIR))
