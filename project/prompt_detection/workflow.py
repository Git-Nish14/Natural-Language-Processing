"""Train once, select on validation, and evaluate saved models separately."""

from collections import defaultdict
import json
import math
from pathlib import Path

from .common import (MODELS, assert_no_development_overlap, environment, markdown_cell,
                     read_config, save_rows, snapshot, text_hash, timestamp,
                     training_data, verify_file)
from .data import ROOT, check_rows, load_rows, write_json
from .metrics import binary_metrics


def file_hash(path):
    import hashlib
    checksum = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def choose_threshold(labels, probabilities, config):
    strategy = config.get("threshold_selection", "fixed")
    if strategy == "fixed":
        threshold = config.get("threshold", 0.5)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must lie between zero and one.")
        return float(threshold)
    if strategy != "validation_f1":
        raise ValueError("Threshold selection must be fixed or validation_f1.")
    positives = sum(labels)
    if not positives:
        raise ValueError("Cannot select an attack F1 threshold without positive validation labels.")
    groups = defaultdict(list)
    for label, value in zip(labels, probabilities):
        groups[float(value)].append(label)
    best_f1, best_threshold, tp, fp = -1.0, 0.5, 0, 0
    for threshold in sorted(groups, reverse=True):
        tp += sum(groups[threshold])
        fp += len(groups[threshold]) - sum(groups[threshold])
        score = 2 * tp / (tp + fp + positives)
        if score > best_f1:
            best_f1, best_threshold = score, threshold
    return best_threshold


def prediction_records(rows, probabilities, threshold):
    if len(rows) != len(probabilities) or not rows:
        raise ValueError("Expected one probability per example in a nonempty input.")
    if any(not math.isfinite(float(value)) or not 0 <= value <= 1 for value in probabilities):
        raise ValueError("Invalid attack probabilities.")
    return [{**row, "probability_attack": float(value), "prediction": int(value >= threshold)}
            for row, value in zip(rows, probabilities)]


def summarize(records):
    result = binary_metrics([row["label"] for row in records], [row["prediction"] for row in records])
    for field in ["category", "source_split"]:
        groups = defaultdict(list)
        for row in records:
            groups[str(row.get(field) or "unlabeled")].append(row)
        result[f"by_{field}"] = {
            name: binary_metrics([row["label"] for row in group], [row["prediction"] for row in group])
            for name, group in sorted(groups.items())}
    return result


def write_evaluation(folder, records, details):
    folder.mkdir(parents=True, exist_ok=False)
    values = summarize(records)
    save_rows(folder / "predictions.jsonl", records)
    write_json(folder / "metrics.json", values)
    write_json(folder / "evaluation.json", {**details, "created_at_utc": timestamp(), "status": "complete"})
    lines = ["# Detector evaluation", "", f"Model: **{details['model']}**. Split: **{details['split']}**.", "",
             "| Examples | Accuracy | Precision | Recall | F1 | False-positive rate |", "|---:|---:|---:|---:|---:|---:|"]
    keys = ["accuracy", "precision", "recall", "f1", "false_positive_rate"]
    formatted = ["N/A" if values[key] is None else f"{values[key]:.4f}" for key in keys]
    lines += [f"| {values['examples']} | " + " | ".join(formatted) + " |", "",
              f"Confusion matrix: `{values['confusion_matrix']}`.", "",
              "Undefined attack metrics on a benign-only set are not evidence of attack detection performance.",
              "", "## Topic/category breakdown", "",
              "| Category | Examples | Recall | False-positive rate |", "|---|---:|---:|---:|"]
    for category, group in values["by_category"].items():
        recall = "N/A" if group["recall"] is None else f"{group['recall']:.4f}"
        fpr = "N/A" if group["false_positive_rate"] is None else f"{group['false_positive_rate']:.4f}"
        lines.append(f"| {markdown_cell(category)} | {group['examples']} | {recall} | {fpr} |")
    lines += ["", "## Error review", "", "These are observed errors; explanations require a reviewer's judgment.", "",
              "| ID | Error | Attack probability | Text |", "|---|---|---:|---|"]
    errors = [row for row in records if row["label"] != row["prediction"]]
    for row in errors[:100]:
        kind = "False positive" if row["label"] == 0 else "False negative"
        lines.append(f"| {markdown_cell(row['id'])} | {kind} | {row['probability_attack']:.4f} | {markdown_cell(row['text'])} |")
    lines += ["", f"Showing up to 100 of {len(errors)} errors. Full predictions are saved in JSONL."]
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return values


def train(model_name="tfidf", dataset="slabs", config_path=None, seed=None, root=ROOT):
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")
    config = read_config(model_name, config_path, root)
    if seed is not None:
        config["seed"] = seed
    training, validation = training_data(dataset, config.get("split_seed", 42), root)
    # Check held-out text/family overlap before spending time fitting any model.
    # Held-out labels and scores are never used for model or threshold selection.
    development = {
        "development_text_hashes": [text_hash(row["text"]) for row in training + validation],
        "development_families": [row["family_id"] for row in training + validation if row.get("family_id")],
    }
    for relative in [f"{dataset}/test.jsonl", "notinject/external_test.jsonl"]:
        path = root / "data/processed" / relative
        if path.exists():
            held_out = load_rows(path)
            check_rows(held_out)
            assert_no_development_overlap(held_out, development)
    run = root / "outputs/runs" / f"{model_name}_{dataset}_{timestamp()}"
    run.mkdir(parents=True, exist_ok=False)
    artifact = run / "artifact"
    artifact.mkdir()
    metadata = {
        "format_version": 1, "status": "training", "model": model_name, "dataset": dataset,
        "seed": config["seed"], "split_seed": config.get("split_seed", 42),
        "config": config, "data_snapshot": snapshot(root),
        "training_ids": [row["id"] for row in training], "validation_ids": [row["id"] for row in validation],
        "development_text_hashes": sorted({text_hash(row["text"]) for row in training + validation}),
        "development_families": sorted({row["family_id"] for row in training + validation if row.get("family_id")}),
        "started_at_utc": timestamp(), "environment": environment(),
    }
    manifest = root / "data/raw/manifest.json"
    if manifest.exists():
        metadata["raw_manifest_sha256"] = file_hash(manifest)
    write_json(run / "run.json", metadata)
    try:
        if model_name in {"tfidf", "word2vec"}:
            import joblib
            from .classical import fit
            model = fit(model_name, training, config)
            joblib.dump(model, artifact / "model.joblib")
            probabilities = model.predict_proba([row["text"] for row in validation])[:, 1].tolist()
        else:
            from .neural import fit, score
            model, tokenizer, device, details = fit(model_name, training, validation, config, artifact, run)
            metadata["transformer"] = details
            probabilities = score(model, tokenizer, [row["text"] for row in validation], config["max_length"],
                                  config["eval_batch_size"], device)
        prediction_records(validation, probabilities, 0.5)
        threshold = choose_threshold([row["label"] for row in validation], probabilities, config)
        metadata["threshold"] = threshold
        metadata["threshold_selection"] = config.get("threshold_selection", "fixed")
        metadata["artifact_sha256"] = {path.relative_to(run).as_posix(): file_hash(path)
                                       for path in sorted(artifact.rglob("*")) if path.is_file()}
        records = prediction_records(validation, probabilities, threshold)
        write_evaluation(run / "validation", records,
                         {"model": model_name, "dataset": dataset, "split": "validation", "threshold": threshold})
        metadata.update(status="complete", completed_at_utc=timestamp())
        write_json(run / "run.json", metadata)
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(run / "run.json", metadata)
        raise
    print(f"Saved trained model: {run}")
    return run


def load_predictor(run, device="auto"):
    run = Path(run)
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if metadata["status"] != "complete":
        raise ValueError("Only completed runs can be loaded.")
    for relative, expected in metadata["artifact_sha256"].items():
        if file_hash(run / relative) != expected:
            raise ValueError(f"Model artifact changed: {relative}")
    if metadata["model"] in {"tfidf", "word2vec"}:
        import joblib
        model = joblib.load(run / "artifact/model.joblib")

        def predict(texts):
            return model.predict_proba(texts)[:, 1].tolist()
    else:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from .neural import device_for, score
        selected_device = device_for(device)
        artifact = run / "artifact"
        tokenizer = AutoTokenizer.from_pretrained(artifact, local_files_only=True, trust_remote_code=False,
                                                 use_fast=metadata["model"] != "deberta")
        model = AutoModelForSequenceClassification.from_pretrained(
            artifact, local_files_only=True, trust_remote_code=False).to(selected_device)

        def predict(texts):
            return score(model, tokenizer, texts, metadata["config"]["max_length"],
                         metadata["config"]["eval_batch_size"], selected_device)
    return metadata, predict


def evaluate(run, split="test", root=ROOT, device="auto"):
    metadata, predict = load_predictor(run, device)
    if split not in {"test", "notinject"}:
        raise ValueError("Evaluation supports test or notinject; validation is saved at training time.")
    dataset = "notinject" if split == "notinject" else metadata["dataset"]
    relative = "notinject/external_test.jsonl" if split == "notinject" else f"{dataset}/test.jsonl"
    path = root / "data/processed" / relative
    verify_file(path, metadata, root)
    rows = load_rows(path)
    check_rows(rows)
    assert_no_development_overlap(rows, metadata)
    records = prediction_records(rows, predict([row["text"] for row in rows]), metadata["threshold"])
    folder = Path(run) / "evaluations" / f"{split}_{timestamp()}"
    details = {"model": metadata["model"], "dataset": dataset, "training_dataset": metadata["dataset"],
               "split": split, "threshold": metadata["threshold"], "data_sha256": file_hash(path)}
    write_evaluation(folder, records, details)
    print(f"Saved evaluation: {folder}")
    return folder
