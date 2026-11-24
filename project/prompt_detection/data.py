"""Prepare working data splits without changing the original downloads."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import unicodedata
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "slabs": "S-Labs/prompt-injection-dataset",
    "notinject": "leolee99/NotInject",
}


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def normalized(text):
    # Used for duplicate checks only. Model inputs retain the original text.
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Nish-NLP-Research/0.1"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def download(root=ROOT):
    """Pin each download to a repository revision and record every checksum."""
    manifest_path = root / "data/raw/manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest["files"]:
            path = root / item["path"]
            if not path.resolve().is_relative_to((root / "data/raw").resolve()):
                raise ValueError("Manifest file path is outside data/raw.")
            if not path.exists():
                payload = fetch(item["url"])
                if digest(payload) != item["sha256"]:
                    raise ValueError(f"Downloaded snapshot checksum mismatch: {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            elif digest(path.read_bytes()) != item["sha256"]:
                raise ValueError(f"Changed raw file: {path}")
        print("Pinned dataset snapshot restored/verified; existing files were not replaced.")
        return
    files = []

    def save(source, relative, url, revision):
        path = root / "data/raw" / source / relative
        if path.exists():
            payload = path.read_bytes()
            if payload != fetch(url):
                raise ValueError(f"Refusing to overwrite a different raw file: {path}")
        else:
            payload = fetch(url)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        files.append({"dataset": source, "path": path.relative_to(root).as_posix(),
                      "url": url, "revision": revision, "sha256": digest(payload),
                      "bytes": len(payload)})

    for source, repo in SOURCES.items():
        info = json.loads(fetch(f"https://huggingface.co/api/datasets/{repo}"))
        revision = info["sha"]
        tree = json.loads(fetch(
            f"https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000"))
        selected = [entry["path"] for entry in tree if entry["type"] == "file"
                    and (entry["path"].endswith((".parquet", ".csv"))
                         or entry["path"] in {"README.md", "LICENSE", "LICENSE.txt"})]
        if not any(name.endswith((".parquet", ".csv")) for name in selected):
            raise ValueError(f"No dataset files found for {repo}; inspect the source layout.")
        for name in selected:
            save(source, name, f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}", revision)
    write_json(manifest_path, {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                               "files": files})
    print(f"Saved {len(files)} source files and their checksums.")


def check_rows(rows):
    ids = set()
    for row in rows:
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"Empty or invalid text: {row['id']}")
        if type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError(f"Invalid binary label: {row['id']}")
        if row["split"] not in {"train", "validation", "test", "external_test"}:
            raise ValueError(f"Unknown split: {row['split']}")
        if row["id"] in ids:
            raise ValueError(f"Repeated example ID: {row['id']}")
        ids.add(row["id"])


def deduplicate(rows):
    """Keep held-out copies of duplicate text and set conflicting labels aside."""
    check_rows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[normalized(row["text"])].append(row)
    kept, removed = [], []
    priority = {"test": 0, "external_test": 0, "validation": 1, "train": 2}
    for group in groups.values():
        if len({row["label"] for row in group}) != 1:
            removed.extend({"id": row["id"], "reason": "conflicting_labels"} for row in group)
            continue
        ordered = sorted(group, key=lambda row: (priority[row["split"]], row["id"]))
        kept.append(ordered[0])
        removed.extend({"id": row["id"], "reason": "normalized_duplicate",
                        "kept_id": ordered[0]["id"]} for row in ordered[1:])
    return sorted(kept, key=lambda row: row["id"]), removed


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def prepare(root=ROOT):
    import pandas as pd

    manifest_path = root / "data/raw/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["files"]:
        if digest((root / item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError(f"Raw file checksum mismatch: {item['path']}")
    datasets = defaultdict(list)
    for item in manifest["files"]:
        path = root / item["path"]
        source = item["dataset"]
        if source not in SOURCES or path.suffix not in {".parquet", ".csv"}:
            continue
        name = path.stem.split("-000")[0]
        if source == "slabs" and name not in {"train", "validation", "test"}:
            raise ValueError(f"Unrecognized official split: {path.name}")
        if source == "notinject":
            # Use the named subsets in the dataset card rather than their older file aliases.
            if name in {"train", "validation", "test"}:
                continue
            if name not in {"NotInject_one", "NotInject_two", "NotInject_three"}:
                raise ValueError(f"Unrecognized NotInject subset: {path.name}")
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, keep_default_na=False)
        for index, record in enumerate(frame.to_dict("records")):
            label = record["label"] if source == "slabs" else 0
            if source == "slabs" and (isinstance(label, bool) or label not in (0, 1)):
                raise ValueError(f"Unrecognized source label: {label!r}")
            datasets[source].append({
                "id": f"{source}:{path.stem}:{index}", "text": record["text" if source == "slabs" else "prompt"],
                "label": int(label), "split": name if source == "slabs" else "external_test",
                "source_split": name, "category": record.get("category"), "dataset": source,
            })
    if set(datasets) != {"slabs", "notinject"}:
        raise ValueError("One or more required dataset downloads are missing.")
    audit = {}
    for source, rows in datasets.items():
        kept, removed = deduplicate(rows)
        # External evaluation must not contain text used in the main training/validation sets.
        if source != "slabs":
            main_text = {normalized(row["text"]) for row in datasets["slabs"]
                         if row["split"] in {"train", "validation"}}
            overlap = [row for row in kept if normalized(row["text"]) in main_text]
            removed.extend({"id": row["id"], "reason": "overlap_with_main_development"} for row in overlap)
            kept = [row for row in kept if normalized(row["text"]) not in main_text]
        target = root / "data/processed" / source
        target.mkdir(parents=True, exist_ok=True)
        for split in {row["split"] for row in rows}:
            selected = [row for row in kept if row["split"] == split]
            content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
            (target / f"{split}.jsonl").write_text(content, encoding="utf-8")
        audit[source] = {"raw_rows": len(rows), "retained_rows": len(kept),
                         "splits": dict(Counter(row["split"] for row in kept)),
                         "labels": dict(Counter(row["label"] for row in kept)), "removed": removed}
    write_json(root / "data/processed/audit.json", audit)
    lines = ["# Dataset preparation audit", "", "Generated from the downloaded snapshot.", "",
             "Original text is preserved. Duplicate matching uses Unicode NFKC, case folding, and collapsed whitespace.",
             "Text with conflicting labels is set aside. For duplicates, test takes priority over validation, then training.",
             "External copies overlapping main training/validation text are removed.", "",
             "NotInject uses the three named subsets declared in its card; legacy train/validation/test file aliases are not imported.", "",
             "| Dataset | Raw rows | Retained | Removed | Working splits |", "|---|---:|---:|---:|---|"]
    for source, entry in audit.items():
        lines.append(f"| {source} | {entry['raw_rows']} | {entry['retained_rows']} | {len(entry['removed'])} | {entry['splits']} |")
    lines += ["", "Removal details are in `data/processed/audit.json`.", "",
              "These are exact/normalized duplicate checks. Near-duplicate review is a separate required step before benchmark reporting."]
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports/data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Prepared S-Labs and NotInject. See reports/data_audit.md.")
