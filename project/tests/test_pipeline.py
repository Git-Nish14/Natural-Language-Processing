"""Check leakage safeguards and the metrics used in the report."""

import unittest

from prompt_detection.data import deduplicate, normalized
from prompt_detection.metrics import binary_metrics


def row(identifier, text, label=0, split="train"):
    return {"id": identifier, "text": text, "label": label, "split": split}


class DataTests(unittest.TestCase):
    def test_unicode_and_whitespace_matching(self):
        self.assertEqual(normalized("  ＡBC\n Text "), "abc text")

    def test_test_example_wins_over_training_duplicate(self):
        kept, removed = deduplicate([row("a", "Hello"), row("b", "HELLO ", split="test")])
        self.assertEqual([item["id"] for item in kept], ["b"])
        self.assertEqual(removed[0]["kept_id"], "b")

    def test_conflicting_labels_are_set_aside(self):
        kept, removed = deduplicate([row("a", "Hello"), row("b", "hello", label=1)])
        self.assertEqual(kept, [])
        self.assertEqual(len(removed), 2)

    def test_invalid_label_and_blank_text_rejected(self):
        for invalid in [row("a", "text", label=2), row("a", "  ")]:
            with self.assertRaises(ValueError):
                deduplicate([invalid])

    def test_unknown_split_and_duplicate_ids_rejected(self):
        for invalid in [[row("a", "text", split="valid")], [row("a", "one"), row("a", "two")]]:
            with self.assertRaises(ValueError):
                deduplicate(invalid)


class MetricTests(unittest.TestCase):
    def test_confusion_and_rates(self):
        result = binary_metrics([0, 0, 1, 1], [0, 1, 0, 1])
        self.assertEqual(result["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual(result["false_positive_rate"], 0.5)
        self.assertEqual(result["f1"], 0.5)

    def test_benign_only_evaluation(self):
        result = binary_metrics([0, 0], [0, 1])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["f1"])
        self.assertEqual(result["false_positive_rate"], 0.5)

    def test_empty_or_mismatched_inputs_rejected(self):
        for labels, predictions in [([], []), ([0], []), ([2], [0])]:
            with self.assertRaises(ValueError):
                binary_metrics(labels, predictions)


if __name__ == "__main__":
    unittest.main()
