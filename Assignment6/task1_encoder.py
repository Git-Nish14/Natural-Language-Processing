"""
Nish M Patel
ODU CS MS - 01276762
NLP Assignment 6 - Task 1: Transformer Encoder for Text Classification
AG News Dataset - 4-class news topic classification
Run: python task1_encoder.py
"""

import os
import math
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from common import word_tokens, seed_everything, write_json, environment

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.edgecolor": "black",
})

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

MAX_LEN = 64
VOCAB_SIZE = 20000
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FF_DIM = 256
DROPOUT = 0.1
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 10
NUM_CLASSES = 4
PATIENCE = 3

DATA_DIR = os.path.join(os.path.dirname(__file__), "agnews_data")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


@lru_cache(maxsize=2)
def _split_indices(texts, labels):
    # Keep equivalent token sequences together while approximately preserving class ratios.
    groups = [" ".join(word_tokens(text)) for text in texts]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    return next(splitter.split(texts, labels, groups))


def split_training_data(texts, labels):
    # Reuse the exact split across screening trials without recomputing group assignment.
    train_idx, val_idx = _split_indices(tuple(texts), tuple(labels))
    return ([texts[i] for i in train_idx], [texts[i] for i in val_idx],
            [labels[i] for i in train_idx], [labels[i] for i in val_idx])


def load_ag_news(path):
    df = pd.read_csv(path, header=0)
    df.columns = ["label", "title", "description"]
    df["label"] = df["label"].astype(int) - 1
    df["text"] = df["title"].fillna("") + " " + df["description"].fillna("")
    df["text"] = df["text"].str.replace(r"\\", " ", regex=True).str.strip()
    return df["text"].tolist(), df["label"].tolist()


def build_vocab(texts, vocab_size):
    counter = Counter()
    for t in texts:
        tokens = word_tokens(t)
        counter.update(tokens)
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counter.most_common(vocab_size - 2):
        vocab[word] = len(vocab)
    return vocab


def encode(text, vocab, max_len):
    tokens = word_tokens(text)[:max_len]
    if not tokens:
        tokens = ["<unk>"]
    ids = [vocab.get(t, 1) for t in tokens]
    mask = [1] * len(ids)
    pad_len = max_len - len(ids)
    ids += [0] * pad_len
    mask += [0] * pad_len
    return ids, mask


class AGNewsDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.data = []
        for text, label in zip(texts, labels):
            ids, mask = encode(text, vocab, max_len)
            self.data.append((
                torch.tensor(ids, dtype=torch.long),
                torch.tensor(mask, dtype=torch.long),
                torch.tensor(label, dtype=torch.long)
            ))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, embed_dim)
        positions = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        H = self.num_heads
        Dh = self.head_dim

        Q = self.q_proj(x).view(B, T, H, Dh).transpose(1, 2)
        K = self.k_proj(x).view(B, T, H, Dh).transpose(1, 2)
        V = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            attn_mask = (mask == 0).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(attn_mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)

        out = torch.matmul(weights, V)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout):
        super().__init__()
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ff = FeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out = self.attn(x, mask)
        x = self.norm1(x + self.drop1(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.drop2(ff_out))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers,
                 ff_dim, max_len, num_classes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_enc = PositionalEncoding(embed_dim, max_len, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, attention_mask)
        x = self.norm(x)
        # Aggregate all real tokens; there is no artificial CLS token in this vocabulary.
        if attention_mask is None:
            attention_mask = input_ids.ne(0)
        weights = attention_mask.unsqueeze(-1).to(x.dtype)
        cls_repr = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        return self.classifier(cls_repr)

    def predict_proba(self, input_ids, attention_mask=None):
        return self(input_ids, attention_mask).softmax(dim=-1)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []
    for ids, mask, labels in loader:
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(ids, mask)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * ids.size(0)
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for ids, mask, labels in loader:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            logits = model(ids, mask)
            loss = criterion(logits, labels)
            total_loss += loss.item() * ids.size(0)
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, all_preds, all_labels


def plot_learning_curves(train_losses, val_losses, train_accs, val_accs, save_dir):
    epochs = range(1, len(train_losses) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, train_losses, "b-o", label="Train Loss", markersize=4)
    axes[0].plot(epochs, val_losses, "r-o", label="Val Loss", markersize=4)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_accs, "b-o", label="Train Accuracy", markersize=4)
    axes[1].plot(epochs, val_accs, "r-o", label="Val Accuracy", markersize=4)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training vs Validation Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "task1_learning_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: task1_learning_curves.png")


def plot_confusion_matrix(labels, preds, class_names, save_dir):
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix - AG News Classifier")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "task1_confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: task1_confusion_matrix.png")


def main(output_dir=None, evaluate_test=True, sample_limit=None, require_gpu=False):
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_gpu and device.type != "cuda":
        raise RuntimeError("Select a Colab GPU runtime before running full training.")
    print(f"Device: {device}")
    save_dir = output_dir or os.path.dirname(__file__)
    os.makedirs(save_dir, exist_ok=True)

    print("Loading AG News data...")
    train_texts, train_labels = load_ag_news(TRAIN_PATH)
    if sample_limit:
        train_texts, _, train_labels, _ = train_test_split(
            train_texts, train_labels, train_size=sample_limit,
            random_state=SEED, stratify=train_labels)
    train_texts, val_texts, train_labels, val_labels = split_training_data(train_texts, train_labels)
    test_texts, test_labels = (load_ag_news(TEST_PATH) if evaluate_test else ([], []))

    print(f"Train: {len(train_texts)}  Val: {len(val_texts)}  Test: {len(test_texts)}")

    print("Building vocabulary...")
    vocab = build_vocab(train_texts, VOCAB_SIZE)
    print(f"Vocabulary size: {len(vocab)}")

    train_ds = AGNewsDataset(train_texts, train_labels, vocab, MAX_LEN)
    val_ds = AGNewsDataset(val_texts, val_labels, vocab, MAX_LEN)
    test_ds = AGNewsDataset(test_texts, test_labels, vocab, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = TransformerEncoder(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        max_len=MAX_LEN,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = -1.0
    best_epoch = 0
    history = []
    patience_counter = 0
    best_model_path = os.path.join(save_dir, "task1_best_model.pt")

    print("\nStarting training...")
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(vl_loss)

        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        train_accs.append(tr_acc)
        val_accs.append(vl_acc)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {vl_loss:.4f} Acc: {vl_acc:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": vl_loss,
                        "train_accuracy": tr_acc, "val_accuracy": vl_acc, "seconds": elapsed})
        write_json(os.path.join(save_dir, "task1_history.json"), history)
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    config = {"max_len": MAX_LEN, "vocab_size": len(vocab), "embed_dim": EMBED_DIM,
              "num_heads": NUM_HEADS, "num_layers": NUM_LAYERS, "ff_dim": FF_DIM,
              "dropout": DROPOUT, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
              "epochs_limit": EPOCHS, "patience": PATIENCE, "seed": SEED,
              "tokenizer": "sklearn CountVectorizer word tokenizer", "pooling": "masked mean"}
    result = {"config": config, "environment": environment(device), "parameters": total_params,
              "split_sizes": {"train": len(train_ds), "validation": len(val_ds), "test": len(test_ds)},
              "best_epoch": best_epoch, "best_val_accuracy": best_val_acc, "history": history,
              "sample_limit": sample_limit, "test_evaluated": evaluate_test}
    write_json(os.path.join(save_dir, "task1_vocab.json"), vocab)
    write_json(os.path.join(save_dir, "task1_config.json"), config)
    plot_learning_curves(train_losses, val_losses, train_accs, val_accs, save_dir)
    if not evaluate_test:
        write_json(os.path.join(save_dir, "task1_metrics.json"), result)
        return result
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    _, test_acc, test_preds, test_labels_all = evaluate(model, test_loader, criterion, device)

    precision = precision_score(test_labels_all, test_preds, average="macro", zero_division=0)
    recall = recall_score(test_labels_all, test_preds, average="macro", zero_division=0)
    f1 = f1_score(test_labels_all, test_preds, average="macro", zero_division=0)
    result["test"] = {"accuracy": test_acc, "precision_macro": precision,
                      "recall_macro": recall, "f1_macro": f1,
                      "confusion_matrix": confusion_matrix(test_labels_all, test_preds, labels=[0,1,2,3]).tolist(),
                      "per_class": classification_report(test_labels_all, test_preds,
                          labels=[0,1,2,3], target_names=CLASS_NAMES, output_dict=True, zero_division=0)}
    result["error_examples"] = [{"text": text, "true": CLASS_NAMES[y], "predicted": CLASS_NAMES[p]}
        for text, y, p in zip(test_texts, test_labels_all, test_preds) if y != p][:12]
    write_json(os.path.join(save_dir, "task1_metrics.json"), result)

    print("\n=== Test Set Results ===")
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    plot_learning_curves(train_losses, val_losses, train_accs, val_accs, save_dir)
    plot_confusion_matrix(test_labels_all, test_preds, CLASS_NAMES, save_dir)

    results_path = os.path.join(save_dir, "task1_results.txt")
    with open(results_path, "w") as f:
        f.write("Task 1 - Transformer Encoder - AG News Classification\n")
        f.write("=" * 55 + "\n\n")
        f.write("Hyperparameters:\n")
        f.write(f"  MAX_LEN={MAX_LEN}, VOCAB_SIZE={VOCAB_SIZE}\n")
        f.write(f"  EMBED_DIM={EMBED_DIM}, NUM_HEADS={NUM_HEADS}, NUM_LAYERS={NUM_LAYERS}\n")
        f.write(f"  FF_DIM={FF_DIM}, DROPOUT={DROPOUT}\n")
        f.write(f"  BATCH_SIZE={BATCH_SIZE}, LR={LEARNING_RATE}\n\n")
        f.write(f"Total parameters: {total_params:,}\n\n")
        f.write("Test Set Metrics:\n")
        f.write(f"  Accuracy:  {test_acc:.4f}\n")
        f.write(f"  Precision: {precision:.4f}\n")
        f.write(f"  Recall:    {recall:.4f}\n")
        f.write(f"  F1 Score:  {f1:.4f}\n\n")
        f.write("Training History:\n")
        f.write(f"{'Epoch':>5} {'Train Loss':>12} {'Val Loss':>10} {'Train Acc':>10} {'Val Acc':>8}\n")
        for i, (tl, vl, ta, va) in enumerate(zip(train_losses, val_losses, train_accs, val_accs), 1):
            f.write(f"{i:>5} {tl:>12.4f} {vl:>10.4f} {ta:>10.4f} {va:>8.4f}\n")

    print(f"\nResults saved to {results_path}")
    print("Task 1 complete.")
    return result


if __name__ == "__main__":
    main()
