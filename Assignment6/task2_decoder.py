"""
Nish M Patel
ODU CS MS - 01276762
NLP Assignment 6 - Task 2: Transformer Decoder for Language Modeling
Wikipedia Sentences Dataset - Next-word prediction
Run: python task2_decoder.py
"""

import os
import math
import time
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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
random.seed(SEED)

SEQ_LEN = 25
VOCAB_SIZE = 10000
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
FF_DIM = 256
DROPOUT = 0.1
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 10
PATIENCE = 3
NUM_WIKI_LINES = 200000

DATA_PATH = os.path.join(os.path.dirname(__file__), "wiki_data", "wikisent2.txt")


def load_wiki_sentences(path, max_lines):
    sentences = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            # The supplied file is plain sentences, not score/sentence CSV.
            text = line.strip()
            if len(word_tokens(text)) >= 5:
                sentences.append(text.lower())
    # Keep identical token sequences out of different data splits.
    return list(dict.fromkeys(" ".join(word_tokens(s)) for s in sentences))


def build_vocab(sentences, vocab_size):
    counter = Counter()
    for s in sentences:
        counter.update(word_tokens(s))
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for word, _ in counter.most_common(vocab_size - 4):
        vocab[word] = len(vocab)
    return vocab


def tokenize(sentence, vocab, seq_len):
    tokens = ["<bos>"] + word_tokens(sentence)[:seq_len - 1] + ["<eos>"]
    ids = [vocab.get(t, 1) for t in tokens]
    pad_len = (seq_len + 1) - len(ids)
    ids += [0] * pad_len
    return ids[: seq_len + 1]


class WikiDataset(Dataset):
    def __init__(self, sentences, vocab, seq_len):
        self.samples = []
        for sent in sentences:
            ids = tokenize(sent, vocab, seq_len)
            if len(ids) >= 2:
                x = torch.tensor(ids[:-1], dtype=torch.long)
                y = torch.tensor(ids[1:], dtype=torch.long)
                self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def causal_mask(size, device):
    mask = torch.tril(torch.ones(size, size, device=device)).bool()
    return mask


class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, embed_dim)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class MultiHeadCausalAttention(nn.Module):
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

    def forward(self, x, causal=True):
        B, T, D = x.shape
        H = self.num_heads
        Dh = self.head_dim

        Q = self.q_proj(x).view(B, T, H, Dh).transpose(1, 2)
        K = self.k_proj(x).view(B, T, H, Dh).transpose(1, 2)
        V = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if causal:
            mask = causal_mask(T, x.device)
            scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)

        out = torch.matmul(weights, V)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.drop(F.relu(self.fc1(x))))


class DecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout):
        super().__init__()
        self.attn = MultiHeadCausalAttention(embed_dim, num_heads, dropout)
        self.ff = FeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        attn_out = self.attn(x, causal=True)
        x = self.norm1(x + self.drop1(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.drop2(ff_out))
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, ff_dim, max_len, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_enc = PositionalEncoding(embed_dim, max_len, dropout)
        self.layers = nn.ModuleList([
            DecoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        out = self.embedding(x)
        out = self.pos_enc(out)
        for layer in self.layers:
            out = layer(out)
        out = self.norm(out)
        return self.lm_head(out)

    def predict_proba(self, x):
        return self(x).softmax(dim=-1)


def compute_perplexity(loss):
    return math.exp(loss) if loss < 709 else float("inf")


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_tokens = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        B, T, V = logits.shape
        loss = criterion(logits.view(B * T, V), y.view(B * T))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        non_pad = (y != 0).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad
    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss, compute_perplexity(avg_loss)


def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            B, T, V = logits.shape
            loss = criterion(logits.view(B * T, V), y.view(B * T))
            non_pad = (y != 0).sum().item()
            total_loss += loss.item() * non_pad
            total_tokens += non_pad
    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss, compute_perplexity(avg_loss)


def generate_text(model, vocab, device, prompt, max_new=20):
    inv_vocab = {v: k for k, v in vocab.items()}
    model.eval()
    tokens = [vocab.get("<bos>", 2)] + [vocab.get(w, 1) for w in word_tokens(prompt)]
    tokens = tokens[:SEQ_LEN]
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([tokens[-SEQ_LEN:]], dtype=torch.long, device=device)
            logits = model(x)
            next_token = logits[0, -1, :].argmax(dim=-1).item()
            if next_token in (0, vocab.get("<eos>", 3)):
                break
            tokens.append(next_token)
    words = [inv_vocab.get(t, "<unk>") for t in tokens[1:]]
    return " ".join(words)


def plot_perplexity(train_ppls, val_ppls, save_dir):
    epochs = range(1, len(train_ppls) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, train_ppls, "b-o", markersize=4, label="Train Perplexity")
    axes[0].plot(epochs, val_ppls, "r-o", markersize=4, label="Val Perplexity")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Perplexity")
    axes[0].set_title("Training vs Validation Perplexity")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    train_losses_plot = [math.log(p) for p in train_ppls]
    val_losses_plot = [math.log(p) for p in val_ppls]
    axes[1].plot(epochs, train_losses_plot, "b-o", markersize=4, label="Train Loss (log)")
    axes[1].plot(epochs, val_losses_plot, "r-o", markersize=4, label="Val Loss (log)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Log Loss")
    axes[1].set_title("Training vs Validation Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "task2_perplexity_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: task2_perplexity_curves.png")


def main(output_dir=None, sample_limit=None, require_gpu=False):
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_gpu and device.type != "cuda":
        raise RuntimeError("Select a Colab GPU runtime before running full training.")
    print(f"Device: {device}")
    save_dir = output_dir or os.path.dirname(__file__)
    os.makedirs(save_dir, exist_ok=True)

    print("Loading Wikipedia sentences...")
    sentences = load_wiki_sentences(DATA_PATH, sample_limit or NUM_WIKI_LINES)
    print(f"Loaded {len(sentences):,} sentences")

    random.shuffle(sentences)
    n_train = int(0.85 * len(sentences))
    n_val = int(0.10 * len(sentences))
    train_sents = sentences[:n_train]
    val_sents = sentences[n_train: n_train + n_val]
    test_sents = sentences[n_train + n_val:]

    print("Building vocabulary...")
    vocab = build_vocab(train_sents, VOCAB_SIZE)
    print(f"Vocabulary size: {len(vocab)}")

    train_ds = WikiDataset(train_sents, vocab, SEQ_LEN)
    val_ds = WikiDataset(val_sents, vocab, SEQ_LEN)
    test_ds = WikiDataset(test_sents, vocab, SEQ_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = TransformerDecoder(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        max_len=SEQ_LEN + 1,
        dropout=DROPOUT
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    train_ppls, val_ppls = [], []
    best_val_loss = float("inf")
    best_epoch = 0
    history = []
    patience_counter = 0
    best_model_path = os.path.join(save_dir, "task2_best_model.pt")

    print("\nStarting training...")
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_ppl = train_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_ppl = eval_epoch(model, val_loader, criterion, device)
        scheduler.step(vl_loss)

        train_ppls.append(tr_ppl)
        val_ppls.append(vl_ppl)

        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": vl_loss,
                        "train_perplexity": tr_ppl, "val_perplexity": vl_ppl, "seconds": elapsed})
        write_json(os.path.join(save_dir, "task2_history.json"), history)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {tr_loss:.4f} PPL: {tr_ppl:.2f} | "
            f"Val Loss: {vl_loss:.4f} PPL: {vl_ppl:.2f} | "
            f"Time: {elapsed:.1f}s"
        )

        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_loss, test_ppl = eval_epoch(model, test_loader, criterion, device)

    print("\n=== Test Set Results ===")
    print(f"Test Loss:       {test_loss:.4f}")
    print(f"Test Perplexity: {test_ppl:.2f}")

    print("\nSample generation:")
    generations = []
    for prompt in ["the history of", "scientists discovered", "the economy grew"]:
        generated = generate_text(model, vocab, device, prompt, max_new=15)
        print(f"  Prompt: '{prompt}' => {generated}")
        generations.append({"prompt": prompt, "text": generated})

    config = {"seq_len": SEQ_LEN, "vocab_size": len(vocab), "embed_dim": EMBED_DIM,
              "num_heads": NUM_HEADS, "num_layers": NUM_LAYERS, "ff_dim": FF_DIM,
              "dropout": DROPOUT, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
              "epochs_limit": EPOCHS, "patience": PATIENCE, "seed": SEED,
              "wiki_lines": sample_limit or NUM_WIKI_LINES,
              "tokenizer": "sklearn CountVectorizer word tokenizer"}
    def unknown_fraction(dataset):
        unknown = sum((y == 1).sum().item() for _, y in dataset)
        total = sum((y != 0).sum().item() for _, y in dataset)
        return unknown / max(total, 1)
    result = {"config": config, "environment": environment(device), "parameters": total_params,
              "split_sizes": {"train": len(train_ds), "validation": len(val_ds), "test": len(test_ds)},
              "best_epoch": best_epoch, "best_val_loss": best_val_loss, "history": history,
              "test": {"loss": test_loss, "perplexity": test_ppl}, "generations": generations,
              "unknown_target_fraction": {"validation": unknown_fraction(val_ds), "test": unknown_fraction(test_ds)},
              "sample_limit": sample_limit}
    write_json(os.path.join(save_dir, "task2_vocab.json"), vocab)
    write_json(os.path.join(save_dir, "task2_config.json"), config)
    write_json(os.path.join(save_dir, "task2_metrics.json"), result)

    plot_perplexity(train_ppls, val_ppls, save_dir)

    results_path = os.path.join(save_dir, "task2_results.txt")
    with open(results_path, "w") as f:
        f.write("Task 2 - Transformer Decoder - Wikipedia Language Model\n")
        f.write("=" * 57 + "\n\n")
        f.write("Hyperparameters:\n")
        f.write(f"  SEQ_LEN={SEQ_LEN}, VOCAB_SIZE={VOCAB_SIZE}\n")
        f.write(f"  EMBED_DIM={EMBED_DIM}, NUM_HEADS={NUM_HEADS}, NUM_LAYERS={NUM_LAYERS}\n")
        f.write(f"  FF_DIM={FF_DIM}, DROPOUT={DROPOUT}\n")
        f.write(f"  BATCH_SIZE={BATCH_SIZE}, LR={LEARNING_RATE}\n")
        f.write(f"  Training sentences: {len(train_sents):,}\n\n")
        f.write(f"Total parameters: {total_params:,}\n\n")
        f.write("Test Set Metrics:\n")
        f.write(f"  Loss:       {test_loss:.4f}\n")
        f.write(f"  Perplexity: {test_ppl:.2f}\n\n")
        f.write("Training History:\n")
        f.write(f"{'Epoch':>5} {'Train PPL':>10} {'Val PPL':>10}\n")
        for i, (tp, vp) in enumerate(zip(train_ppls, val_ppls), 1):
            f.write(f"{i:>5} {tp:>10.2f} {vp:>10.2f}\n")

    print(f"\nResults saved to {results_path}")
    print("Task 2 complete.")
    return result


if __name__ == "__main__":
    main()
