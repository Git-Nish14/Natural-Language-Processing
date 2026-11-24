"""Binary metrics with attack as the positive class."""


def binary_metrics(labels, predictions):
    if not labels or len(labels) != len(predictions):
        raise ValueError("Expected equally sized, nonempty labels and predictions.")
    if any(value not in (0, 1) for value in [*labels, *predictions]):
        raise ValueError("Labels and predictions must be binary.")
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    return {
        "examples": len(labels), "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
