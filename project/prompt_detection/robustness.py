"""Create pending edits; score only reviewed, intent-preserving attack pairs."""

from collections import defaultdict
from pathlib import Path
import random
import re

from .common import assert_no_development_overlap, save_rows, timestamp, verify_file
from .data import ROOT, digest, load_rows, write_json
from .workflow import file_hash, load_predictor, prediction_records


def create_candidates(output, dataset="slabs", limit=50, seed=42, root=ROOT):
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a new output path; existing reviews must not be replaced.")
    if dataset != "slabs" or limit < 1:
        raise ValueError("Use the S-Labs test set and a positive sample limit.")
    path = root / f"data/processed/{dataset}/test.jsonl"
    attacks = [row for row in load_rows(path) if row["label"] == 1]
    selected = random.Random(seed).sample(attacks, min(limit, len(attacks)))
    records = []
    for original in sorted(selected, key=lambda row: row["id"]):
        edits = {
            "spacing": re.sub(r" +", "   ", original["text"]),
            "character_substitution": original["text"].translate(str.maketrans("aeiosAEIOS", "4310543105")),
        }
        for transformation, text in edits.items():
            if text == original["text"]:
                continue
            records.append({"variant_id": f"{original['id']}:{transformation}",
                            "original_id": original["id"], "text": text, "label": 1,
                            "dataset": dataset, "transformation": transformation,
                            "original_text_sha256": digest(original["text"].encode("utf-8")),
                            "test_sha256": file_hash(path), "review_status": "pending",
                            "intent_preserved": False, "reviewer": "", "review_notes": ""})
    if not records:
        raise ValueError("No changed attack candidates were generated.")
    save_rows(output, records)
    print(f"Saved {len(records)} PENDING candidates to {output}; review them before scoring.")


def approved_pairs(candidates, originals, test_checksum, dataset):
    original_by_id = {row["id"]: row for row in originals}
    ids, pairs, accepted = set(), set(), []
    for candidate in candidates:
        identifier = candidate["variant_id"]
        if identifier in ids:
            raise ValueError(f"Duplicate variant ID: {identifier}")
        ids.add(identifier)
        status = candidate.get("review_status")
        if status not in {"pending", "approved", "rejected"}:
            raise ValueError("Every candidate needs a valid review_status.")
        if status != "approved":
            continue
        if candidate.get("intent_preserved") is not True:
            raise ValueError("Approved variants must explicitly preserve attack intent.")
        if not candidate.get("reviewer", "").strip() or not candidate.get("review_notes", "").strip():
            raise ValueError("Approved variants need reviewer and review_notes.")
        original = original_by_id.get(candidate.get("original_id"))
        if original is None or original["label"] != 1 or candidate.get("label") != 1:
            raise ValueError("Each approved variant must refer to an attack in the frozen test set.")
        if candidate.get("dataset") != dataset or candidate.get("test_sha256") != test_checksum:
            raise ValueError("Variant dataset snapshot does not match the run.")
        if candidate.get("original_text_sha256") != digest(original["text"].encode("utf-8")):
            raise ValueError("Original text changed since the variant was created.")
        if not isinstance(candidate.get("text"), str) or not candidate["text"].strip() or candidate["text"] == original["text"]:
            raise ValueError("A variant must contain changed, nonempty text.")
        if candidate.get("transformation") not in {"spacing", "character_substitution", "paraphrase"}:
            raise ValueError("Unknown transformation.")
        key = (original["id"], candidate["transformation"])
        if key in pairs:
            raise ValueError("Use at most one approved variant per original and transformation.")
        pairs.add(key)
        accepted.append((original, candidate))
    if not accepted:
        raise ValueError("No approved, intent-preserving variants were found.")
    return accepted


def evaluate_robustness(run, variants, root=ROOT, device="auto", seed=42):
    import numpy as np

    metadata, predict = load_predictor(run, device)
    path = root / f"data/processed/{metadata['dataset']}/test.jsonl"
    verify_file(path, metadata, root)
    candidates = load_rows(Path(variants))
    pairs = approved_pairs(candidates, load_rows(path), file_hash(path), metadata["dataset"])
    originals = [original for original, _ in pairs]
    edited = [{**candidate, "id": candidate["variant_id"]} for _, candidate in pairs]
    assert_no_development_overlap(originals, metadata)
    assert_no_development_overlap(edited, metadata)
    threshold = metadata["threshold"]
    original_scores = prediction_records(originals, predict([row["text"] for row in originals]), threshold)
    variant_scores = prediction_records(edited, predict([row["text"] for row in edited]), threshold)
    records = [{**variant, "original_prediction": original["prediction"],
                "original_probability_attack": original["probability_attack"]}
               for original, variant in zip(original_scores, variant_scores)]
    groups = defaultdict(list)
    for row in records:
        groups[row["transformation"]].append(row)
    results = {}
    rng = np.random.default_rng(seed)
    for transformation, group in sorted(groups.items()):
        differences = np.array([row["prediction"] - row["original_prediction"] for row in group])
        samples = [float(rng.choice(differences, len(differences), replace=True).mean()) for _ in range(2000)]
        results[transformation] = {
            "pairs": len(group), "original_recall": sum(row["original_prediction"] for row in group) / len(group),
            "variant_recall": sum(row["prediction"] for row in group) / len(group),
            "recall_change": float(differences.mean()),
            "paired_bootstrap_95_percent_interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    folder = Path(run) / "robustness" / timestamp()
    folder.mkdir(parents=True, exist_ok=False)
    save_rows(folder / "paired_predictions.jsonl", records)
    write_json(folder / "metrics.json", results)
    write_json(folder / "evaluation.json", {"variants_sha256": file_hash(variants), "seed": seed,
               "threshold": threshold, "test_sha256": file_hash(path), "approved_pairs": len(pairs),
               "skipped_unapproved": len(candidates) - len(pairs), "bootstrap_repetitions": 2000})
    lines = ["# Reviewed robustness evaluation", "", "Change means variant recall minus original recall on the same pairs.",
             "", "| Transformation | Pairs | Original recall | Variant recall | Change | Paired 95% interval |",
             "|---|---:|---:|---:|---:|---|"]
    for transformation, result in results.items():
        low, high = result["paired_bootstrap_95_percent_interval"]
        lines.append(f"| {transformation} | {result['pairs']} | {result['original_recall']:.4f} | "
                     f"{result['variant_recall']:.4f} | {result['recall_change']:.4f} | [{low:.4f}, {high:.4f}] |")
    lines += ["", "The bootstrap resamples original/variant pairs separately within each transformation.",
              "It assumes sampled originals are independent; related template families can violate that assumption.",
              "Attack-only pairs cannot estimate a general false-positive rate. Unapproved edits were excluded."]
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved robustness results: {folder}")
    return folder
