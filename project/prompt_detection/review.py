"""Apply review decisions and back up the previous data splits."""

from collections import defaultdict
from pathlib import Path
import shutil

from .common import save_rows, timestamp
from .data import ROOT, check_rows, load_rows, write_json


def apply_review(decisions_path, root=ROOT):
    paths = sorted((root / "data/processed").glob("*/*.jsonl"))
    rows_by_path = {path: load_rows(path) for path in paths}
    all_rows = [row for rows in rows_by_path.values() for row in rows]
    check_rows(all_rows)
    lookup = {row["id"]: row for row in all_rows}
    decisions = load_rows(Path(decisions_path))
    if not decisions:
        raise ValueError("Review decisions are empty.")
    by_id = {}
    for decision in decisions:
        identifier = decision["id"]
        if identifier not in lookup or identifier in by_id:
            raise ValueError(f"Unknown or repeated decision ID: {identifier}")
        if not decision.get("reviewer", "").strip() or not decision.get("reason", "").strip():
            raise ValueError("Each review decision requires reviewer and reason.")
        if decision["action"] not in {"exclude", "assign_family"}:
            raise ValueError("Review action must be exclude or assign_family.")
        if decision["action"] == "assign_family" and not decision.get("family_id", "").strip():
            raise ValueError("Family assignments require a nonempty family_id.")
        by_id[identifier] = decision
    proposed = {}
    for path, rows in rows_by_path.items():
        kept = []
        for row in rows:
            decision = by_id.get(row["id"])
            if decision and decision["action"] == "exclude":
                continue
            if decision:
                row = {**row, "family_id": decision["family_id"]}
            kept.append(row)
        if not kept:
            raise ValueError(f"Review would empty {path.name}.")
        if path.parent.name == "slabs" and {row["label"] for row in kept} != {0, 1}:
            raise ValueError("Review would remove an entire class from a model split.")
        proposed[path] = kept
    families = defaultdict(set)
    for rows in proposed.values():
        for row in rows:
            if row.get("family_id"):
                families[(row["dataset"], row["family_id"])].add(row["split"])
    if any(len(splits) > 1 for splits in families.values()):
        raise ValueError("A reviewed family crosses source splits. Exclude the development copies before applying the review.")
    backup = root / "data/interim/review_snapshots" / timestamp()
    for path, rows in proposed.items():
        target = backup / path.relative_to(root / "data/processed")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        save_rows(path, rows)
    write_json(backup / "decisions.json", decisions)
    lines = ["# Applied data review", "", f"Backup of the previous working copies: `{backup.relative_to(root)}`.", "",
             f"Applied {len(decisions)} decisions, including {sum(d['action'] == 'exclude' for d in decisions)} exclusions.",
             "Raw downloads were not modified. Re-run the data profile and near-duplicate audit before training.",
             "Running preparation again regenerates the pre-review copies; apply these decisions again afterward."]
    report = root / "reports" / f"review_{backup.name}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Applied review. Previous working copies are preserved in {backup}")
