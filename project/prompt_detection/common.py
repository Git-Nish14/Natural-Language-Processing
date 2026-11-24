"""Shared helpers for settings, files, and data checks."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import tomllib

from .data import ROOT, check_rows, digest, load_rows, normalized, write_json


MODELS = ("tfidf", "word2vec", "bert", "roberta", "deberta")


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def text_hash(text):
    return digest(normalized(text).encode("utf-8"))


def save_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                            for row in rows), encoding="utf-8")


def read_config(model, path=None, root=ROOT):
    default = model if model in {"tfidf", "word2vec"} else "transformers"
    path = Path(path) if path else root / f"configs/{default}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8-sig"))


def environment():
    packages = {}
    for name in ["numpy", "pandas", "pyarrow", "scikit-learn", "joblib", "torch",
                 "transformers", "gensim", "sentencepiece", "safetensors"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def snapshot(root=ROOT):
    paths = sorted((root / "data/processed").glob("*/*.jsonl"))
    if not paths:
        raise ValueError("No prepared data found. Prepare the datasets first.")
    return {path.relative_to(root).as_posix(): digest(path.read_bytes()) for path in paths}


def verify_file(path, metadata, root=ROOT):
    key = Path(path).resolve().relative_to(root.resolve()).as_posix()
    if metadata["data_snapshot"].get(key) != digest(Path(path).read_bytes()):
        raise ValueError(f"Dataset differs from this run's snapshot: {key}")


def validate_partition(training, validation):
    check_rows(training + validation)
    for name, rows in [("training", training), ("validation", validation)]:
        if {row["label"] for row in rows} != {0, 1}:
            raise ValueError(f"{name} must contain both classes.")
    if {text_hash(row["text"]) for row in training} & {text_hash(row["text"]) for row in validation}:
        raise ValueError("Training and validation contain matching normalized text.")
    training_families = {row["family_id"] for row in training if row.get("family_id")}
    if training_families & {row["family_id"] for row in validation if row.get("family_id")}:
        raise ValueError("Training and validation share a reviewed family.")


def training_data(dataset, seed, root=ROOT):
    if dataset != "slabs":
        raise ValueError("Only S-Labs can be used for training; NotInject is evaluation-only.")
    training = load_rows(root / "data/processed/slabs/train.jsonl")
    validation = load_rows(root / "data/processed/slabs/validation.jsonl")
    validate_partition(training, validation)
    return training, validation


def assert_no_development_overlap(rows, metadata):
    development = set(metadata["development_text_hashes"])
    if any(text_hash(row["text"]) in development for row in rows):
        raise ValueError("Evaluation text overlaps this run's training/validation data.")
    families = set(metadata.get("development_families", []))
    if any(row.get("family_id") in families for row in rows if row.get("family_id")):
        raise ValueError("Evaluation shares a reviewed family with development data.")


def markdown_cell(value, limit=600):
    import html
    value = html.escape(str(value), quote=False).replace("\n", " ").replace("\r", " ")
    for char in ["\\", "|", "`", "*", "_", "[", "]"]:
        value = value.replace(char, "\\" + char)
    return value[:limit]


def stable_hash(value):
    # Avoid per-process Python hash randomization in Gensim initialization.
    return int.from_bytes(hashlib.sha256(str(value).encode("utf-8")).digest()[:8], "little")
