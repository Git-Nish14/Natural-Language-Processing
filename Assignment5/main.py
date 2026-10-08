"""
Nish M Patel
ODU CS MS - 01276762
NLP Module 5 - Sequence Labeling with HMM and CRF
Run python main.py to train the models and print results and error analysis.
"""

import csv
import io
import math
import random
import time
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
BROWN_DIR = BASE_DIR / "_extracted_brown" / "_extracted_brown"
GMB_PATH = BASE_DIR / "gmb" / "GMB_dataset.txt"
POS_SEED = 42
NER_SEED = 43
EPOCHS = 5
LEARNING_RATE = 0.01
L2 = 0.0001
HMM_SMOOTHING = 1e-6



# Shared data preparation: preserve sentence boundaries and keep duplicate
# word sequences together in the same training or test partition.

PENN_TAGS = frozenset({
    "CC", "CD", "DT", "EX", "FW", "IN", "JJ", "JJR", "JJS", "LS",
    "MD", "NN", "NNS", "NNP", "NNPS", "PDT", "POS", "PRP", "PRP$",
    "RB", "RBR", "RBS", "RP", "SYM", "TO", "UH", "VB", "VBD", "VBG",
    "VBN", "VBP", "VBZ", "WDT", "WP", "WP$", "WRB", "$", "#", ".",
    ",", ":", "``", "''", "(", ")", "-LRB-", "-RRB-",
})


def load_brown(data_dir, max_files=None):
    """Load Brown and exclude entire sentences with unsupported/broken rows.

    Ambiguous labels such as ``CD|NN`` are not arbitrarily assigned one tag.
    Counts and source locations of every excluded sentence are returned.
    ``max_files`` selects the first files in sorted filename order.
    """
    paths = sorted(Path(data_dir).glob("*.txt"))
    if max_files is not None:
        if max_files < 1:
            raise ValueError("max_files must be positive")
        paths = paths[:max_files]
    if not paths:
        raise ValueError(f"No Brown .txt files found in {data_dir}")

    sentences, sources, excluded = [], [], []
    raw_tags, accepted_tags, unsupported_tags = Counter(), Counter(), Counter()
    rejected_reasons = Counter()
    raw_sentence_count = raw_token_count = malformed_count = 0
    malformed_examples = []

    for path in paths:
        sentence_number = 0
        rows = []

        def finish_sentence():
            nonlocal rows, sentence_number, raw_sentence_count, raw_token_count
            nonlocal malformed_count
            if not rows:
                return
            sentence_number += 1
            source = {
                "source_index": raw_sentence_count,
                "file": path.name,
                "sentence_number": sentence_number,
            }
            raw_sentence_count += 1
            raw_token_count += len(rows)
            parsed, unsupported = [], Counter()
            malformed = False
            for line_number, line in rows:
                parts = line.split()
                if len(parts) != 2:
                    malformed = True
                    malformed_count += 1
                    if len(malformed_examples) < 10:
                        malformed_examples.append({
                            "file": path.name, "line": line_number, "text": line,
                        })
                    continue
                word, tag = parts
                raw_tags[tag] += 1
                parsed.append((word, tag))
                if tag not in PENN_TAGS:
                    unsupported[tag] += 1
                    unsupported_tags[tag] += 1
            reasons = []
            if malformed:
                reasons.append("malformed_rows")
            if unsupported:
                reasons.append("unsupported_labels")
            if reasons:
                rejected_reasons.update(reasons)
                excluded.append({
                    **source, "token_count": len(rows), "reasons": reasons,
                    "unsupported_labels": dict(sorted(unsupported.items())),
                })
            else:
                sentences.append(parsed)
                sources.append(source)
                accepted_tags.update(tag for _, tag in parsed)
            rows = []

        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                line = line.strip()
                if line:
                    rows.append((line_number, line))
                else:
                    finish_sentence()
        finish_sentence()

    accepted_tokens = sum(map(len, sentences))
    metadata = {
        "files": [path.name for path in paths],
        "file_count": len(paths),
        "raw_sentence_count": raw_sentence_count,
        "raw_token_count": raw_token_count,
        "sentence_count": len(sentences),
        "token_count": accepted_tokens,
        "excluded_sentence_count": len(excluded),
        "excluded_token_count": raw_token_count - accepted_tokens,
        "excluded_reason_counts": dict(sorted(rejected_reasons.items())),
        "unsupported_tag_counts": dict(sorted(unsupported_tags.items())),
        "raw_tag_counts": dict(sorted(raw_tags.items())),
        "tag_counts": dict(sorted(accepted_tags.items())),
        "malformed_line_count": malformed_count,
        "malformed_examples": malformed_examples,
        "source_indices": [source["source_index"] for source in sources],
        "sentence_sources": sources,
        "excluded_sentences": excluded,
        "label_policy": (
            "Exclude whole sentences containing unsupported labels or malformed "
            "rows; retain supplied '(' and ')' punctuation tags."
        ),
    }
    return sentences, metadata


def load_gmb(path):
    """Load the tab-separated GMB file and validate its gold BIO labels.

    Sentences are formed from contiguous ``Sentence #`` values. Malformed rows,
    repeated noncontiguous sentence IDs, and invalid gold BIO labels raise an
    error instead of silently changing the evaluation data.
    """
    sentences, sentence_ids = [], []
    current, current_id = [], None
    seen_ids = set()
    counts = Counter()

    def finish_sentence():
        nonlocal current
        if current:
            previous_type = None
            for word, _, tag in current:
                if tag == "O":
                    previous_type = None
                elif len(tag) > 2 and tag[:2] in ("B-", "I-"):
                    if tag.startswith("I-") and previous_type != tag[2:]:
                        raise ValueError(
                            f"Invalid gold BIO continuation {tag!r} at {word!r} "
                            f"in GMB sentence {current_id}"
                        )
                    previous_type = tag[2:]
                else:
                    raise ValueError(f"Invalid GMB BIO label {tag!r}")
            sentences.append(current)
            sentence_ids.append(current_id)
            seen_ids.add(current_id)
            current = []

    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        # This supplied file contains Windows-1252 ellipsis and degree bytes.
        # Preserve them rather than dropping undecodable characters.
        text = raw.decode("cp1252")
        encoding = "cp1252"
    with io.StringIO(text, newline="") as stream:
        # Quotes are literal word tokens in this TSV, not field delimiters.
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None)
        required = ("Sentence #", "Word", "POS", "Tag")
        if header is None or any(name not in header for name in required):
            raise ValueError("GMB header must contain Sentence #, Word, POS, Tag")
        columns = [header.index(name) for name in required]
        for row in reader:
            if not row or all(not value.strip() for value in row):
                continue
            if len(row) <= max(columns):
                raise ValueError(f"Incomplete GMB row at line {reader.line_num}")
            sid, word, pos, tag = (row[index].strip() for index in columns)
            if not all((sid, word, pos, tag)):
                raise ValueError(f"Empty GMB field at line {reader.line_num}")
            if sid != current_id:
                finish_sentence()
                if sid in seen_ids:
                    raise ValueError(f"Noncontiguous GMB sentence ID {sid!r}")
                current_id = sid
            current.append((word, pos, tag))
            counts[tag] += 1
        finish_sentence()
    if not sentences:
        raise ValueError("GMB corpus contains no sentences")
    return sentences, {
        "encoding": encoding,
        "sentence_count": len(sentences),
        "token_count": sum(map(len, sentences)),
        "tag_counts": dict(sorted(counts.items())),
        "source_indices": list(range(len(sentences))),
        "sentence_ids": sentence_ids,
        "bio_validation": "All gold labels have valid BIO transitions.",
    }


def grouped_split(sentences, test_fraction=0.2, seed=42, source_indices=None):
    """Split by identical word sequences using a local RNG.

    Every duplicate word sequence stays on one side, even if its annotations
    differ. Whole groups are assigned to the test set until the requested
    sentence count is reached, so the final fraction can differ slightly.
    Original corpus order is retained within each returned partition.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    if source_indices is None:
        source_indices = list(range(len(sentences)))
    if len(source_indices) != len(sentences):
        raise ValueError("source_indices must align with sentences")
    if len(set(source_indices)) != len(source_indices):
        raise ValueError("source_indices must be unique")
    groups = {}
    for index, sentence in enumerate(sentences):
        if not sentence:
            raise ValueError("Cannot split empty sentences")
        key = tuple(token[0] for token in sentence)
        groups.setdefault(key, []).append(index)
    if len(groups) < 2:
        raise ValueError("At least two distinct word sequences are needed")
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    target = max(1, round(len(sentences) * test_fraction))
    test_index_set = set()
    # Reserve one group for training even when a large test fraction is used.
    for key in keys[:-1]:
        test_index_set.update(groups[key])
        if len(test_index_set) >= target:
            break
    train_indices = [i for i in range(len(sentences)) if i not in test_index_set]
    test_indices = [i for i in range(len(sentences)) if i in test_index_set]
    train = [sentences[i] for i in train_indices]
    test = [sentences[i] for i in test_indices]
    manifest = {
        "seed": seed,
        "requested_test_fraction": test_fraction,
        "actual_test_fraction": len(test) / len(sentences),
        "grouping": "Identical case-sensitive word sequences share a partition.",
        "unique_sentence_groups": len(groups),
        "duplicate_sentence_count": len(sentences) - len(groups),
        "train_sentence_count": len(train),
        "test_sentence_count": len(test),
        "train_token_count": sum(map(len, train)),
        "test_token_count": sum(map(len, test)),
        "train_indices": train_indices,
        "test_indices": test_indices,
        "train_source_indices": [source_indices[i] for i in train_indices],
        "test_source_indices": [source_indices[i] for i in test_indices],
        "overlapping_word_sequences": 0,
    }
    return train, test, manifest


def save_test_set(sentences, path, mode="pos"):
    """Write labeled sentences, separated by a blank line, without a header."""
    if mode not in ("pos", "ner"):
        raise ValueError("mode must be 'pos' or 'ner'")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    separator = " " if mode == "pos" else "\t"
    expected_fields = 2 if mode == "pos" else 3
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for sentence in sentences:
            for token in sentence:
                if len(token) != expected_fields:
                    raise ValueError(f"Expected {expected_fields} fields per token")
                stream.write(separator.join(token) + "\n")
            stream.write("\n")


# Shared calculations: stable probability sums and Viterbi backtracking.

def _logsumexp(values, axis=None):
    """Compute log(sum(exp(values))) without overflowing."""
    values = np.asarray(values)
    maximum = np.max(values, axis=axis, keepdims=True)
    shift = np.where(np.isfinite(maximum), maximum, 0.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result = shift + np.log(np.exp(values - shift).sum(axis=axis, keepdims=True))
    return result.squeeze() if axis is None else result.squeeze(axis=axis)


def _best_path(unary, transitions, start):
    """Viterbi for scores indexed as transitions[previous_tag, current_tag]."""
    n, k = unary.shape
    if n == 0:
        return []
    scores = start + unary[0]
    back = np.zeros((n, k), dtype=np.int32)
    columns = np.arange(k)
    for i in range(1, n):
        candidates = scores[:, None] + transitions
        back[i] = np.argmax(candidates, axis=0)
        scores = candidates[back[i], columns] + unary[i]
    path = [int(np.argmax(scores))]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return path[::-1]


# Task 1: Estimate HMM start, transition, and emission probabilities.
# Viterbi finds the most probable POS sequence for each sentence.

class HMM:
    """Supervised first-order HMM with additive smoothing and an unknown word."""

    def __init__(self, alpha=1e-6):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.tags = []
        self.vocab = set()
        self.init_lp = {}
        self.trans_lp = {}
        self.emit_lp = {}

    def train(self, sentences):
        initial = Counter()
        transitions = defaultdict(Counter)
        emissions = defaultdict(Counter)
        tag_counts = Counter()
        self.vocab = set()
        for sentence in sentences:
            if not sentence:
                continue
            initial[sentence[0][1]] += 1
            for i, (word, tag) in enumerate(sentence):
                emissions[tag][word] += 1
                tag_counts[tag] += 1
                self.vocab.add(word)
                if i:
                    transitions[sentence[i - 1][1]][tag] += 1
        if not tag_counts:
            raise ValueError("HMM training requires at least one tagged token")

        self.tags = sorted(tag_counts)
        k, a = len(self.tags), self.alpha
        self.init_lp = {
            tag: math.log((initial[tag] + a) / (sum(initial.values()) + a * k))
            for tag in self.tags
        }
        self.trans_lp = {}
        self.emit_lp = {}
        self._unknown_lp = {}
        for tag in self.tags:
            denominator = sum(transitions[tag].values()) + a * k
            self.trans_lp[tag] = {
                following: math.log((transitions[tag][following] + a) / denominator)
                for following in self.tags
            }
            denominator = tag_counts[tag] + a * (len(self.vocab) + 1)
            self.emit_lp[tag] = {
                word: math.log((count + a) / denominator)
                for word, count in emissions[tag].items()
            }
            self._unknown_lp[tag] = math.log(a / denominator)
        self._initial = np.array([self.init_lp[tag] for tag in self.tags])
        self._transitions = np.array([
            [self.trans_lp[previous][current] for current in self.tags]
            for previous in self.tags
        ])
        self._unknown = np.array([self._unknown_lp[tag] for tag in self.tags])
        self._emission_cache = {}
        return self

    def _emit(self, tag, word):
        return self.emit_lp[tag].get(word, self._unknown_lp[tag])

    def viterbi(self, words):
        if not words:
            return []
        if not self.tags:
            raise ValueError("Train the HMM before making predictions")
        unary = np.empty((len(words), len(self.tags)))
        for i, word in enumerate(words):
            if word not in self.vocab:
                unary[i] = self._unknown
            else:
                if word not in self._emission_cache:
                    self._emission_cache[word] = np.array([
                        self._emit(tag, word) for tag in self.tags
                    ])
                unary[i] = self._emission_cache[word]
        return [self.tags[i] for i in _best_path(unary, self._transitions, self._initial)]

    predict = viterbi


# Task 2: Describe words by their spelling and nearby words.
# The linear-chain CRF learns feature and transition weights from scratch.

def _shape(word):
    if not word:
        return ""
    chars = []
    for c in word:
        if c.isupper():   chars.append("X")
        elif c.islower(): chars.append("x")
        elif c.isdigit(): chars.append("d")
        else:             chars.append(c)
    compressed = [chars[0]]
    for c in chars[1:]:
        if c != compressed[-1]:
            compressed.append(c)
    return "".join(compressed)


def pos_feats(words, i):
    w  = words[i]
    wl = w.lower()
    f  = []
    f.append("w=" + wl)
    f.append("shp=" + _shape(w))
    f.append("cap=" + str(w[0].isupper()))
    f.append("allcap=" + str(w.isupper()))
    f.append("dig=" + str(any(c.isdigit() for c in w)))
    f.append("hyp=" + str("-" in w))
    f.append("punc=" + str(not any(c.isalnum() for c in w)))
    for k in (1, 2, 3, 4):
        if len(wl) >= k:
            f.append(f"p{k}={wl[:k]}")
            f.append(f"s{k}={wl[-k:]}")
    f.append("pw=" + (words[i-1].lower() if i > 0 else "<S>"))
    f.append("nw=" + (words[i+1].lower() if i < len(words) - 1 else "</S>"))
    if i > 0:
        f.append("pcap=" + str(words[i-1][0].isupper()))
    if i < len(words) - 1:
        f.append("ncap=" + str(words[i+1][0].isupper()))
    f.append("BIAS")
    return f


def pos_feature_fn(words, extra, i):
    return pos_feats(words, i)


# Cache feature occurrences and use forward-backward to calculate the
# expected counts needed for the CRF likelihood gradient.

_Encoded = namedtuple("_Encoded", "active features tokens gold length")


class CRF:
    """Linear-chain CRF trained by conditional likelihood and online SGD.

    The objective is mean sentence log-likelihood minus l2 * ||weights||^2 / 2.
    Unary features are supplied by feat_fn(words, extra, token_index).
    Transition and sentence-start weights are learned alongside unary weights.
    """

    def __init__(self, tags, feat_fn, l2=0.0001):
        self.tags = sorted(set(tags))
        if not self.tags or l2 < 0:
            raise ValueError("CRF requires labels and a nonnegative L2 coefficient")
        self.tag2id = {tag: i for i, tag in enumerate(self.tags)}
        self.K = len(self.tags)
        self.feat_fn = feat_fn
        self.l2 = l2
        self.feat2id = {}
        self.w = None
        self.w_trans = None
        self.w_start = None
        self._scale = 1.0

    def _encode(self, words, extra, gold=None, add_features=False):
        feature_ids, token_ids = [], []
        for i in range(len(words)):
            for feature in self.feat_fn(words, extra, i):
                if add_features and feature not in self.feat2id:
                    self.feat2id[feature] = len(self.feat2id)
                if feature in self.feat2id:
                    feature_ids.append(self.feat2id[feature])
                    token_ids.append(i)
        active, local_ids = np.unique(np.asarray(feature_ids, dtype=np.int32), return_inverse=True)
        if gold is not None and len(words) != len(gold):
            raise ValueError("The words and labels must have the same length")
        gold_ids = None if gold is None else np.array([self.tag2id[t] for t in gold], dtype=np.int32)
        return _Encoded(active, local_ids.astype(np.int32),
                        np.asarray(token_ids, dtype=np.int32), gold_ids, len(words))

    def _build_vocab(self, data):
        self.feat2id = {}
        encoded = [self._encode(words, extra, gold, add_features=True)
                   for words, extra, gold in data if words]
        self.w = np.zeros((self.K, len(self.feat2id)))
        self.w_trans = np.zeros((self.K, self.K))
        self.w_start = np.zeros(self.K)
        self._scale = 1.0
        return encoded

    def _encoded_unary(self, encoded):
        unary = np.zeros((encoded.length, self.K))
        selected = self.w[:, encoded.active] * self._scale
        np.add.at(unary, encoded.tokens, selected[:, encoded.features].T)
        return unary

    def _unary(self, words, extra=None):
        if self.w is None:
            raise ValueError("Train the CRF before making predictions")
        return self._encoded_unary(self._encode(words, extra))

    def _forward(self, unary):
        forward = np.empty_like(unary)
        if len(unary):
            forward[0] = unary[0] + self.w_start
        for i in range(1, len(unary)):
            forward[i] = _logsumexp(forward[i - 1, :, None] + self.w_trans, axis=0) + unary[i]
        return forward

    def _backward(self, unary):
        backward = np.zeros_like(unary)
        for i in range(len(unary) - 2, -1, -1):
            backward[i] = _logsumexp(self.w_trans + unary[i + 1] + backward[i + 1], axis=1)
        return backward

    def _log_expectations(self, unary):
        """Log-space fallback for exceptionally large score differences."""
        forward, backward = self._forward(unary), self._backward(unary)
        log_z = float(_logsumexp(forward[-1]))
        marginal = np.exp(forward + backward - log_z)
        pairs = np.zeros_like(self.w_trans)
        for i in range(1, len(unary)):
            pairs += np.exp(forward[i - 1, :, None] + self.w_trans
                            + unary[i] + backward[i] - log_z)
        return marginal, pairs, log_z

    def _expectations(self, unary):
        """Scaled forward-backward, with the same distribution as log-space DP.

        Subtracting maxima before exponentiation and normalizing each forward
        row keeps probabilities well scaled. All removed constants are restored
        in log Z. Transition exponentials are computed once per sentence.
        """
        n = len(unary)
        if n == 0:
            return np.empty((0, self.K)), np.zeros_like(self.w_trans), 0.0
        transition_shift = float(self.w_trans.max())
        unary_shift = unary.max(axis=1)
        start_shift = float(self.w_start.max())
        transitions = np.exp(self.w_trans - transition_shift)
        emissions = np.exp(unary - unary_shift[:, None])
        forward, backward = np.empty_like(unary), np.empty_like(unary)
        normalizers = np.empty(n)
        forward[0] = np.exp(self.w_start - start_shift) * emissions[0]
        normalizers[0] = forward[0].sum()
        if normalizers[0] <= 0:
            return self._log_expectations(unary)
        forward[0] /= normalizers[0]
        for i in range(1, n):
            forward[i] = (forward[i - 1] @ transitions) * emissions[i]
            normalizers[i] = forward[i].sum()
            if normalizers[i] <= 0 or not np.isfinite(normalizers[i]):
                return self._log_expectations(unary)
            forward[i] /= normalizers[i]
        backward[-1] = 1.0
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for i in range(n - 2, -1, -1):
                backward[i] = transitions @ (emissions[i + 1] * backward[i + 1]) / normalizers[i + 1]
            marginal = forward * backward
            # Sum the pairwise marginals without allocating an n x K x K array.
            pairs = transitions * (forward[:-1].T @ (
                emissions[1:] * backward[1:] / normalizers[1:, None]))
        if not np.isfinite(marginal).all() or not np.isfinite(pairs).all():
            return self._log_expectations(unary)
        log_z = (np.log(normalizers).sum() + unary_shift.sum()
                 + (n - 1) * transition_shift + start_shift)
        return marginal, pairs, float(log_z)

    def _active_gradient(self, encoded):
        unary = self._encoded_unary(encoded)
        marginal, expected_pairs, log_z = self._expectations(unary)
        gradient = np.zeros((self.K, len(encoded.active)))
        transitions = -expected_pairs
        start = np.zeros(self.K)
        if encoded.length == 0:
            return gradient, transitions, start, 0.0
        gold = encoded.gold
        residual = -marginal
        residual[np.arange(encoded.length), gold] += 1.0
        np.add.at(gradient.T, encoded.features, residual[encoded.tokens])
        np.add.at(transitions, (gold[:-1], gold[1:]), 1.0)
        start[:] = residual[0]
        score = (unary[np.arange(encoded.length), gold].sum()
                 + self.w_start[gold[0]] + self.w_trans[gold[:-1], gold[1:]].sum())
        return gradient, transitions, start, float(score - log_z)

    def _gradient(self, words, extra, gold):
        """Dense, unregularized gradient for small numerical checks only."""
        encoded = self._encode(words, extra, gold)
        active_gradient, transitions, start, likelihood = self._active_gradient(encoded)
        gradient = np.zeros_like(self.w)
        gradient[:, encoded.active] = active_gradient
        return gradient, transitions, start, likelihood

    def _materialize_weights(self):
        self.w *= self._scale
        self._scale = 1.0

    def _step(self, encoded, lr):
        gradient, transitions, start, likelihood = self._active_gradient(encoded)
        decay = 1.0 - lr * self.l2
        # Actual unary weights are scale * w. Changing the scale applies exact
        # L2 decay to every column, including features absent from this sentence.
        self._scale *= decay
        if self._scale < 1e-8:
            self._materialize_weights()
        self.w[:, encoded.active] += (lr / self._scale) * gradient
        self.w_trans *= decay
        self.w_trans += lr * transitions
        self.w_start *= decay
        self.w_start += lr * start
        return likelihood

    def train(self, data, n_epochs=5, lr=0.01, seed=42):
        if lr <= 0 or not 0 < 1.0 - lr * self.l2 <= 1.0 or n_epochs < 1:
            raise ValueError("Require positive epochs/lr and 0 <= lr*l2 < 1")
        print("  Building and caching training features...", flush=True)
        encoded = self._build_vocab(data)
        if not encoded:
            raise ValueError("CRF training requires at least one labeled sentence")
        print(f"  Features: {len(self.feat2id):,} | Labels: {self.K}", flush=True)
        rng = random.Random(seed)
        order = list(range(len(encoded)))
        history = []
        for epoch in range(1, n_epochs + 1):
            rng.shuffle(order)
            total_likelihood = 0.0
            started = time.perf_counter()
            for step, index in enumerate(order, 1):
                total_likelihood += self._step(encoded[index], lr)
                if step % 2000 == 0 or step == len(order):
                    print(f"  Epoch {epoch}/{n_epochs} | sentences {step:,}/{len(order):,}"
                          f" | mean log-likelihood {total_likelihood / step:.4f}", flush=True)
            history.append({"epoch": epoch,
                            "mean_log_likelihood": total_likelihood / len(order),
                            "seconds": time.perf_counter() - started})
        self._materialize_weights()
        return history

    def viterbi(self, words, extra=None):
        if not words:
            return []
        unary = self._unary(words, extra)
        return [self.tags[i] for i in _best_path(unary, self.w_trans, self.w_start)]

    predict = viterbi


# Task 3: Reuse the CRF for NER, adding supplied POS tags and small
# person, location, and organization word lists to the input features.

PERSON_NAMES = {
    "john","james","robert","michael","william","mary","patricia","jennifer",
    "linda","richard","charles","joseph","thomas","christopher","daniel",
    "paul","mark","donald","george","barbara","susan","jessica","sarah",
    "karen","lisa","nancy","betty","margaret","sandra","ashley","emily",
    "dorothy","kimberly","carol","michelle","amanda","melissa","deborah",
    "stephanie","rebecca","sharon","laura","cynthia","kathleen","amy",
    "angela","anna","brenda","pamela","emma","elizabeth","helen","samantha",
    "katherine","maria","heather","diane","ruth","julie","olivia","peter",
    "andrew","david","steven","kevin","brian","timothy","anthony","larry",
    "jeffrey","frank","scott","eric","stephen","raymond","gregory","joshua",
    "walter","patrick","harold","douglas","henry","carl","arthur","ryan",
    "roger","jack","albert","jonathan","justin","terry","gerald","keith","samuel",
}


GEO_WORDS = {
    "united","states","america","china","india","russia","germany","france",
    "britain","england","canada","australia","japan","korea","iraq","iran",
    "pakistan","afghanistan","london","paris","washington","beijing","moscow",
    "berlin","tokyo","york","angeles","chicago","texas","florida","california",
    "africa","europe","asia","atlantic","pacific","gulf","river","lake",
    "mountain","island","city","province","street","avenue","bay","ohio",
    "georgia","virginia","maryland","michigan","illinois","pennsylvania",
    "colorado","arizona","nevada","oregon","seattle","boston","denver",
    "dallas","houston","miami","atlanta","detroit",
}


ORG_WORDS = {
    "inc","corp","ltd","llc","company","bank","group","institute","university",
    "college","school","hospital","association","organization","government",
    "department","ministry","agency","committee","council","union","party",
    "foundation","trust","fund","board","office","bureau","administration",
    "commission","authority","corporation","enterprises","international",
    "national","federal","global","systems","services","solutions","technologies",
}


def ner_feats(words, pos_tags, i):
    w  = words[i]
    wl = w.lower()
    f  = []
    f.append("w=" + wl)
    f.append("shp=" + _shape(w))
    f.append("cap=" + str(w[0].isupper()))
    f.append("allcap=" + str(w.isupper()))
    f.append("dig=" + str(any(c.isdigit() for c in w)))
    f.append("hyp=" + str("-" in w))
    f.append("punc=" + str(not any(c.isalnum() for c in w)))
    for k in (1, 2, 3, 4):
        if len(wl) >= k:
            f.append(f"p{k}={wl[:k]}")
            f.append(f"s{k}={wl[-k:]}")
    f.append("pos=" + pos_tags[i])
    f.append("pw="   + (words[i-1].lower() if i > 0              else "<S>"))
    f.append("ppos=" + (pos_tags[i-1]      if i > 0              else "<S>"))
    f.append("nw="   + (words[i+1].lower() if i < len(words) - 1 else "</S>"))
    f.append("npos=" + (pos_tags[i+1]      if i < len(words) - 1 else "</S>"))
    if i > 1:
        f.append("ppw=" + words[i-2].lower())
    if i < len(words) - 2:
        f.append("nnw=" + words[i+2].lower())
    f.append("pcap=" + str(words[i-1][0].isupper() if i > 0 else False))
    f.append("gaz_per=" + str(wl in PERSON_NAMES))
    f.append("gaz_geo=" + str(wl in GEO_WORDS))
    f.append("gaz_org=" + str(wl in ORG_WORDS))
    f.append("BIAS")
    return f


# Task 4: Measure accuracy and exact entity matches, then collect
# common confusions and contextual examples for the final report.

def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _prf(tp, fp, fn):
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "support": tp + fn, "predicted": tp + fp,
        "precision": precision, "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
    }


def _validate_prediction(words, gold, predicted):
    if len(predicted) != len(words) or len(gold) != len(words):
        raise ValueError("Predicted and gold label counts must match word count")
    if not words:
        raise ValueError("Cannot evaluate an empty sentence")


def evaluate_pos(model, sentences, training_vocabulary=None, predict_fn=None,
                 max_examples=20):
    """Return token/sentence accuracy, confusion counts, and contextual errors.

    ``predict_fn(words)`` overrides ``model.predict(words)``; this permits an
    HMM's ``viterbi`` method. Known-word status is based only on the supplied
    training vocabulary. If omitted, known/unknown statistics are ``None``.
    """
    predict = predict_fn if predict_fn is not None else model.predict
    vocabulary = None if training_vocabulary is None else set(training_vocabulary)
    confusion, gold_counts, predicted_counts, correct_counts = (
        Counter(), Counter(), Counter(), Counter()
    )
    first_errors = {}
    known_tokens = known_correct = unknown_tokens = unknown_correct = 0
    tokens = correct = exact_sentences = 0
    predictions = []
    for sentence_index, sentence in enumerate(sentences):
        words = [word for word, _ in sentence]
        gold = [tag for _, tag in sentence]
        predicted = list(predict(words))
        _validate_prediction(words, gold, predicted)
        exact_sentences += gold == predicted
        predictions.append({
            "sentence_index": sentence_index, "words": words,
            "gold": gold, "predicted": predicted,
        })
        for index, (word, actual, guess) in enumerate(zip(words, gold, predicted)):
            tokens += 1
            gold_counts[actual] += 1
            predicted_counts[guess] += 1
            matched = actual == guess
            correct += matched
            known = None if vocabulary is None else word in vocabulary
            if known is True:
                known_tokens += 1
                known_correct += matched
            elif known is False:
                unknown_tokens += 1
                unknown_correct += matched
            if matched:
                correct_counts[actual] += 1
            else:
                pair = (actual, guess)
                confusion[pair] += 1
                if pair not in first_errors:
                    first_errors[pair] = {
                        "sentence_index": sentence_index, "token_index": index,
                        "word": word, "gold": actual, "predicted": guess,
                        "known_word": known,
                        "context": " ".join(words[max(0, index - 5):index + 6]),
                    }
    if not predictions:
        raise ValueError("Cannot evaluate an empty POS test set")
    sorted_confusions = sorted(confusion, key=lambda pair: (-confusion[pair], pair))
    per_tag = {}
    for tag in sorted(set(gold_counts) | set(predicted_counts)):
        tp = correct_counts[tag]
        per_tag[tag] = _prf(tp, predicted_counts[tag] - tp, gold_counts[tag] - tp)
    metrics = {
        "sentences": len(predictions), "tokens": tokens, "correct": correct,
        "errors": tokens - correct, "accuracy": _ratio(correct, tokens),
        "exact_sentences": exact_sentences,
        "sentence_accuracy": _ratio(exact_sentences, len(predictions)),
        "known_words": None if vocabulary is None else {
            "tokens": known_tokens, "correct": known_correct,
            "accuracy": _ratio(known_correct, known_tokens),
        },
        "unknown_words": None if vocabulary is None else {
            "tokens": unknown_tokens, "correct": unknown_correct,
            "accuracy": _ratio(unknown_correct, unknown_tokens),
        },
        "per_tag": per_tag,
        "confusions": [
            {"gold": pair[0], "predicted": pair[1], "count": confusion[pair]}
            for pair in sorted_confusions
        ],
        "error_examples": [first_errors[pair] for pair in sorted_confusions[:max_examples]],
    }
    return metrics, predictions


def _parse_bio(tags):
    spans = set()
    current_type = start = None
    normalized_starts = 0
    for index, tag in enumerate(tags):
        if tag == "O":
            prefix, entity_type = "O", None
        elif isinstance(tag, str) and len(tag) > 2 and tag[:2] in ("B-", "I-"):
            prefix, entity_type = tag[:1], tag[2:]
        else:
            raise ValueError(f"Invalid BIO label {tag!r}")
        continues = prefix == "I" and current_type == entity_type
        if prefix == "I" and not continues:
            normalized_starts += 1
        if not continues:
            if current_type is not None:
                spans.add((start, index, current_type))
            if prefix in ("B", "I"):
                start, current_type = index, entity_type
            else:
                start = current_type = None
    if current_type is not None:
        spans.add((start, len(tags), current_type))
    return spans, normalized_starts


def bio_spans(tags):
    """Return ``(start, exclusive_end, type)`` entities from BIO labels.

    An orphan ``I-X`` or an ``I-X`` following another entity type begins a new
    X entity. Thus invalid continuations still count as entity predictions.
    """
    return _parse_bio(tags)[0]


def _error_category(span, other_spans, unmatched_name):
    start, end, entity_type = span
    if any((a, b) == (start, end) for a, b, _ in other_spans):
        return "type"
    overlapping = [(a, b, t) for a, b, t in other_spans if a < end and start < b]
    if any(t == entity_type for _, _, t in overlapping):
        return "boundary"
    if overlapping:
        return "boundary_and_type"
    return unmatched_name


def _span_description(span, words):
    start, end, entity_type = span
    return {
        "start": start, "end": end, "type": entity_type,
        "text": " ".join(words[start:end]),
    }


def _span_error_example(sentence_index, span, other_spans, words, category):
    start, end, _ = span
    return {
        "sentence_index": sentence_index,
        **_span_description(span, words),
        "category": category,
        "context": " ".join(words[max(0, start - 5):end + 5]),
        "overlapping_entities": [
            _span_description(other, words) for other in sorted(other_spans)
            if other[0] < end and start < other[1]
        ],
    }


def evaluate_ner(model, sentences, predict_fn=None, max_examples=20):
    """Evaluate exact entity boundaries and types, with error diagnostics.

    Input sentences contain ``(word, pos, BIO_tag)`` triples.
    ``predict_fn(words, pos_tags)`` overrides ``model.predict``. Diagnostics
    categorize each false positive and false negative independently; their
    category counts sum to the corresponding overall FP/FN totals.
    """
    predict = predict_fn if predict_fn is not None else model.predict
    true_positive, false_positive, false_negative = Counter(), Counter(), Counter()
    fp_categories = Counter({name: 0 for name in ("type", "boundary", "boundary_and_type", "spurious")})
    fn_categories = Counter({name: 0 for name in ("type", "boundary", "boundary_and_type", "missed")})
    fp_samples, fn_samples = defaultdict(list), defaultdict(list)
    token_confusions = Counter()
    predictions = []
    tokens = token_correct = normalized_gold = normalized_predicted = 0
    for sentence_index, sentence in enumerate(sentences):
        words = [word for word, _, _ in sentence]
        pos = [tag for _, tag, _ in sentence]
        gold = [tag for _, _, tag in sentence]
        predicted = list(predict(words, pos))
        _validate_prediction(words, gold, predicted)
        gold_spans, gold_invalid = _parse_bio(gold)
        predicted_spans, pred_invalid = _parse_bio(predicted)
        normalized_gold += gold_invalid
        normalized_predicted += pred_invalid
        tokens += len(words)
        for actual, guess in zip(gold, predicted):
            token_correct += actual == guess
            if actual != guess:
                token_confusions[(actual, guess)] += 1
        for span in gold_spans & predicted_spans:
            true_positive[span[2]] += 1
        for span in sorted(predicted_spans - gold_spans):
            false_positive[span[2]] += 1
            category = _error_category(span, gold_spans, "spurious")
            fp_categories[category] += 1
            bucket = fp_samples[(category, span[2])]
            if len(bucket) < 2:
                bucket.append(_span_error_example(sentence_index, span, gold_spans, words, category))
        for span in sorted(gold_spans - predicted_spans):
            false_negative[span[2]] += 1
            category = _error_category(span, predicted_spans, "missed")
            fn_categories[category] += 1
            bucket = fn_samples[(category, span[2])]
            if len(bucket) < 2:
                bucket.append(_span_error_example(sentence_index, span, predicted_spans, words, category))
        predictions.append({
            "sentence_index": sentence_index, "words": words, "pos": pos,
            "gold": gold, "predicted": predicted,
            "gold_entities": [_span_description(span, words) for span in sorted(gold_spans)],
            "predicted_entities": [_span_description(span, words) for span in sorted(predicted_spans)],
        })
    if not predictions:
        raise ValueError("Cannot evaluate an empty NER test set")

    def select_examples(buckets):
        # Show one example from each type/category before taking second examples.
        keys = sorted(buckets)
        return [buckets[key][i] for i in range(2) for key in keys
                if i < len(buckets[key])][:max_examples]

    types = sorted(set(true_positive) | set(false_positive) | set(false_negative))
    metrics = {
        "sentences": len(predictions), "tokens": tokens,
        "token_correct": token_correct,
        "token_accuracy": _ratio(token_correct, tokens),
        "overall": _prf(sum(true_positive.values()), sum(false_positive.values()),
                        sum(false_negative.values())),
        "per_type": {
            entity_type: _prf(true_positive[entity_type], false_positive[entity_type],
                              false_negative[entity_type])
            for entity_type in types
        },
        "false_positive_categories": dict(fp_categories),
        "false_negative_categories": dict(fn_categories),
        "false_positive_examples": select_examples(fp_samples),
        "false_negative_examples": select_examples(fn_samples),
        "invalid_i_starts": {"gold": normalized_gold, "predicted": normalized_predicted},
        "token_confusions": [
            {"gold": actual, "predicted": guess, "count": count}
            for (actual, guess), count in sorted(token_confusions.items(),
                                                 key=lambda item: (-item[1], item[0]))
        ],
        "span_convention": "Zero-based token indices; end is exclusive; exact boundary and type match.",
        "invalid_bio_policy": "Treat orphan or type-changing I-X as the beginning of a new X entity.",
    }
    return metrics, predictions



# Print the measured results and examples used to interpret the errors.

def print_pos_results(metrics):
    print(f"  Token accuracy: {100 * metrics['accuracy']:.2f}% "
          f"({metrics['correct']:,}/{metrics['tokens']:,})")
    print(f"  Complete-sentence accuracy: {100 * metrics['sentence_accuracy']:.2f}%")
    for label, key in [("Known words", "known_words"), ("Unknown words", "unknown_words")]:
        group = metrics[key]
        print(f"  {label}: {100 * group['accuracy']:.2f}% on {group['tokens']:,} tokens")
    print("  Most common errors (gold -> predicted):")
    for error in metrics['confusions'][:10]:
        print(f"    {error['gold']:6} -> {error['predicted']:6} {error['count']:5}")
    print("  Examples from the test set:")
    for error in metrics['error_examples'][:6]:
        print(f"    {error['word']!r}: {error['gold']} -> {error['predicted']} "
              f"| {error['context']}")


def print_ner_results(metrics):
    print(f"  {'Entity':8} {'Gold':>6} {'Precision':>10} {'Recall':>9} {'F1':>9}")
    for label, scores in list(metrics['per_type'].items()) + [('Overall', metrics['overall'])]:
        print(f"  {label:8} {scores['support']:6} {100*scores['precision']:9.2f}% "
              f"{100*scores['recall']:8.2f}% {100*scores['f1']:8.2f}%")
    overall = metrics['overall']
    print(f"  Exact matches: {overall['tp']}; false positives: {overall['fp']}; "
          f"false negatives: {overall['fn']}")
    print(f"  Token accuracy (including O): {100*metrics['token_accuracy']:.2f}%")
    print("  False positive categories:", metrics['false_positive_categories'])
    print("  False negative categories:", metrics['false_negative_categories'])
    print("  Invalid I-label starts treated as new entities:", metrics['invalid_i_starts'])
    for label, key in [("Incorrect predicted entities", 'false_positive_examples'),
                       ("Missed gold entities", 'false_negative_examples')]:
        print(f"  {label}:")
        for error in metrics[key][:8]:
            others = ', '.join(f"{item['text']} ({item['type']})"
                               for item in error['overlapping_entities']) or 'none'
            print(f"    {error['text']!r} ({error['type']}, {error['category']}) "
                  f"| overlapping entities: {others} | {error['context']}")


# Run all tasks on fixed held-out splits. Only the two required test files
# are written; numerical results and error examples are printed to the terminal.

def main():
    started = time.perf_counter()
    print("NLP Module 5: Sequence Labeling with HMM and CRF", flush=True)
    brown, brown_info = load_brown(BROWN_DIR)
    gmb, gmb_info = load_gmb(GMB_PATH)
    train_pos, test_pos, _ = grouped_split(
        brown, seed=POS_SEED, source_indices=brown_info['source_indices'])
    train_ner, test_ner, _ = grouped_split(
        gmb, seed=NER_SEED, source_indices=gmb_info['source_indices'])
    save_test_set(test_pos, BASE_DIR / 'pos_test.txt')
    save_test_set(test_ner, BASE_DIR / 'ner_test.txt', mode='ner')
    print(f"Brown: {brown_info['file_count']} files; "
          f"{brown_info['excluded_sentence_count']} sentences excluded for malformed rows or labels.")
    print(f"  POS training: {len(train_pos):,} sentences, {sum(map(len, train_pos)):,} tokens")
    print(f"  POS test: {len(test_pos):,} sentences, {sum(map(len, test_pos)):,} tokens")
    print(f"  NER training: {len(train_ner):,} sentences, {sum(map(len, train_ner)):,} tokens")
    print(f"  NER test: {len(test_ner):,} sentences, {sum(map(len, test_ner)):,} tokens")
    print(f"  CRF settings: {EPOCHS} epochs, learning rate {LEARNING_RATE}, L2 {L2}", flush=True)

    # Task 1: Train and evaluate the HMM on the shared Brown split.
    print("\nTask 1: HMM POS Tagging", flush=True)
    hmm = HMM(alpha=HMM_SMOOTHING)
    hmm.train(train_pos)
    training_vocabulary = hmm.vocab
    hmm_metrics, _ = evaluate_pos(hmm, test_pos, training_vocabulary)
    print_pos_results(hmm_metrics)
    del hmm

    # Task 2: Train the POS CRF on exactly the same training sentences.
    print("\nTask 2: CRF POS Tagging", flush=True)
    pos_data = [([w for w, _ in sent], None, [t for _, t in sent]) for sent in train_pos]
    crf_pos = CRF({t for sent in train_pos for _, t in sent}, pos_feature_fn, l2=L2)
    pos_history = crf_pos.train(pos_data, n_epochs=EPOCHS, lr=LEARNING_RATE, seed=POS_SEED)
    crf_metrics, _ = evaluate_pos(crf_pos, test_pos, training_vocabulary)
    print_pos_results(crf_metrics)
    del crf_pos, pos_data

    # Task 3: Train the NER CRF using words and the supplied POS annotations.
    print("\nTask 3: CRF Named Entity Recognition", flush=True)
    ner_data = [([w for w, _, _ in sent], [p for _, p, _ in sent],
                 [t for _, _, t in sent]) for sent in train_ner]
    crf_ner = CRF({t for sent in train_ner for _, _, t in sent}, ner_feats, l2=L2)
    ner_history = crf_ner.train(ner_data, n_epochs=EPOCHS, lr=LEARNING_RATE, seed=NER_SEED)
    ner_metrics, _ = evaluate_ner(crf_ner, test_ner)
    print_ner_results(ner_metrics)

    # Task 4: Compare POS results and summarize the findings for the report.
    print("\nTask 4: Comparison and Summary")
    print(f"  HMM POS accuracy: {100*hmm_metrics['accuracy']:.2f}%")
    print(f"  CRF POS accuracy: {100*crf_metrics['accuracy']:.2f}%")
    difference = 100 * (crf_metrics['accuracy'] - hmm_metrics['accuracy'])
    print(f"  CRF minus HMM: {difference:+.2f} percentage points")
    print(f"  NER precision: {100*ner_metrics['overall']['precision']:.2f}%")
    print(f"  NER recall: {100*ner_metrics['overall']['recall']:.2f}%")
    print(f"  NER F1: {100*ner_metrics['overall']['f1']:.2f}%")
    print("  Mean online log-likelihood by epoch:")
    for pos_epoch, ner_epoch in zip(pos_history, ner_history):
        print(f"    Epoch {pos_epoch['epoch']}: POS {pos_epoch['mean_log_likelihood']:.4f}, "
              f"NER {ner_epoch['mean_log_likelihood']:.4f}")
    print(f"\nFinished in {(time.perf_counter()-started)/60:.1f} minutes.")
    print("Saved pos_test.txt (Tasks 1 and 2) and ner_test.txt (Task 3).")
    return {'hmm_pos': hmm_metrics, 'crf_pos': crf_metrics, 'crf_ner': ner_metrics}


if __name__ == '__main__':
    main()
