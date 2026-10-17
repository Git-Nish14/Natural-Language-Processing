"""Shared preprocessing and result serialization for Module 6."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer

# Standard scikit-learn word tokenizer; keep single-character words and numbers.
_word_tokenizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()


def word_tokens(text):
    return _word_tokenizer(text.lower())


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def environment(device):
    return {"torch": torch.__version__, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
