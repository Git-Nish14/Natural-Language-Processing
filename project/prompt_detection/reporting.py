"""Build comparison tables from completed model runs."""

import json
from pathlib import Path
import statistics

from .common import markdown_cell, timestamp
from .data import ROOT, digest, load_rows, write_json


def build_report(runs, split="validation", output=None, root=ROOT):
    rows, signatures, identities = [], set(), set()
    if not runs:
        raise ValueError("Provide at least one completed run.")
    for run in map(Path, runs):
        metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
        if metadata["status"] != "complete":
            raise ValueError(f"Incomplete run: {run}")
        identity = (metadata["model"], metadata["dataset"], metadata["seed"])
        if identity in identities:
            raise ValueError("Select only one run per model/dataset/seed to avoid counting repeats as independent runs.")
        identities.add(identity)
        if split == "validation":
            folder = run / "validation"
        else:
            folders = sorted(path for path in (run / "evaluations").glob(f"{split}_*")
                             if (path / "evaluation.json").exists())
            if not folders:
                raise ValueError(f"No {split} evaluation found for {run}")
            folder = folders[-1]
        details = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        if details.get("status") != "complete":
            raise ValueError("Incomplete evaluation.")
        predictions = load_rows(folder / "predictions.jsonl")
        # Match text and labels as well as IDs before combining results.
        examples = sorted((row["id"], row["text"], row["label"]) for row in predictions)
        signature = digest(json.dumps(examples, ensure_ascii=False).encode("utf-8"))
        development = digest(json.dumps({"training": sorted(metadata["training_ids"]),
                                         "validation": sorted(metadata["validation_ids"])}).encode("utf-8"))
        signatures.add((metadata["dataset"], signature, development,
                        json.dumps(metadata["data_snapshot"], sort_keys=True)))
        values = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        rows.append({"run": str(run), "evaluation": str(folder), "model": metadata["model"],
                     "seed": metadata["seed"], "threshold": metadata["threshold"], "metrics": values})
    if len(signatures) != 1:
        raise ValueError("Runs use different evaluation examples, dataset snapshots, or development partitions. Report them separately.")
    target = Path(output) if output else root / "reports" / f"comparison_{split}_{timestamp()}.md"
    if target.exists():
        raise ValueError("Choose a new report path; existing reports are not overwritten.")
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Model comparison", "", f"Evaluation split: **{split}**.", "",
             "Rows come from the explicitly selected completed runs. Matching input snapshots and development partitions were checked.",
             "The most recent saved evaluation of the requested split is used for each run.", "",
             "| Model | Seed | Threshold | Accuracy | Precision | Recall | F1 | FPR | TN / FP / FN / TP |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    keys = ["accuracy", "precision", "recall", "f1", "false_positive_rate"]
    for row in rows:
        values = row["metrics"]
        cells = ["N/A" if values[key] is None else f"{values[key]:.4f}" for key in keys]
        confusion = values["confusion_matrix"]
        counts = " / ".join(str(confusion[key]) for key in ["tn", "fp", "fn", "tp"])
        lines.append(f"| {row['model']} | {row['seed']} | {row['threshold']:.4f} | " + " | ".join(cells) + f" | {counts} |")
    lines += ["", "## Across-seed variation", "", "Sample standard deviations describe the selected training seeds, not dataset uncertainty.",
              "", "| Model | Seeds | Mean F1 | Sample SD of F1 |", "|---|---:|---:|---:|"]
    for model in sorted({row["model"] for row in rows}):
        scores = [row["metrics"]["f1"] for row in rows if row["model"] == model and row["metrics"]["f1"] is not None]
        mean = f"{statistics.mean(scores):.4f}" if scores else "N/A"
        deviation = f"{statistics.stdev(scores):.4f}" if len(scores) > 1 else "N/A"
        lines.append(f"| {model} | {sum(row['model'] == model for row in rows)} | {mean} | {deviation} |")
    lines += ["", "## Provenance", ""]
    lines.extend(f"- Run: `{markdown_cell(row['run'])}`; evaluation: `{markdown_cell(row['evaluation'])}`." for row in rows)
    lines += ["", "## Interpretation", "",
              "Describe the observed tradeoff between missed attacks and false alarms after reviewing the saved predictions.",
              "Do not infer robustness or unfamiliar-category performance from this aggregate table.",
              "A benign-only benchmark has no attack recall or attack F1. Review family leakage before making final claims."]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(target.with_suffix(".json"), {"split": split, "runs": rows})
    print(f"Saved comparison report: {target}")
    return target
