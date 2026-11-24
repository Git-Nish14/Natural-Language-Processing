"""Find similar examples across data splits without changing the data."""

from collections import Counter

from .common import snapshot, training_data
from .data import ROOT, load_rows, write_json


def audit_near(root=ROOT, threshold=0.90):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    if not 0 <= threshold <= 1:
        raise ValueError("Similarity threshold must lie between zero and one.")
    training, validation = training_data("slabs", 42, root)
    candidates = []
    counts = {}
    comparisons = [
        ("validation", validation, training),
        ("test", load_rows(root / "data/processed/slabs/test.jsonl"), training + validation),
        ("notinject", load_rows(root / "data/processed/notinject/external_test.jsonl"), training + validation),
    ]
    for name, rows, reference in comparisons:
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=100000)
        vectors = vectorizer.fit_transform([row["text"] for row in reference])
        search = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(vectors)
        count = 0
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            distances, indices = search.kneighbors(vectorizer.transform([row["text"] for row in batch]))
            for row, distance, index in zip(batch, distances[:, 0], indices[:, 0]):
                similarity = float(np.clip(1 - distance, 0, 1))
                if similarity >= threshold:
                    count += 1
                    match = reference[int(index)]
                    candidates.append({"evaluation_id": row["id"], "reference_id": match["id"],
                                       "reference_split": match["split"],
                                       **({"training_id": match["id"]} if match["split"] == "train" else {}),
                                       "evaluation_set": name, "cosine_similarity": similarity,
                                       "review_status": "pending"})
        counts[name] = {"examined": len(rows), "flagged": count, "reference_examples": len(reference)}
    candidate_file = "near_duplicate_candidates.json"
    write_json(root / "data/processed" / candidate_file, {
        "method": "nearest development neighbor; character TF-IDF 3-5 grams, min_df=2, max_features=100000",
        "dataset": "slabs", "data_snapshot": snapshot(root),
        "threshold": threshold, "counts": counts, "candidates": candidates})
    lines = ["# Near-duplicate audit", "", f"Candidate threshold: cosine similarity >= {threshold:.2f}.", "",
             "Character TF-IDF is fitted on reference text for this diagnostic only. It is separate from the detector's vectorizer.",
             "Validation is checked against training; test and NotInject are checked against training plus validation.",
             "Training dataset: S-Labs. This does not establish semantic independence.", "",
             "| Evaluation set | Examined | Flagged for review |", "|---|---:|---:|"]
    lines.extend(f"| {name} | {value['examined']} | {value['flagged']} |" for name, value in counts.items())
    lines += ["", "## Review status", "", "All candidates are pending human review. No candidate was automatically removed.",
              f"Pair IDs and scores are in `data/processed/{candidate_file}`.",
              "Review shared templates and attack families before freezing the final benchmark.",
              "A top-one lexical search can miss semantic paraphrases, lower-scoring template families, and relationships within training data."]
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports/near_duplicate_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Flagged {len(candidates)} possible overlaps for review.")


def profile(root=ROOT):
    lines = ["# Dataset profile", "", "Counts and character lengths refer to the prepared working copies.", "",
             "| Dataset / split | Examples | Benign | Attack | Min chars | Median chars | Max chars |", "|---|---:|---:|---:|---:|---:|---:|"]
    for source in ["slabs", "notinject"]:
        for path in sorted((root / "data/processed" / source).glob("*.jsonl")):
            rows = load_rows(path)
            labels = Counter(row["label"] for row in rows)
            lengths = sorted(len(row["text"]) for row in rows)
            if not lengths:
                raise ValueError(f"Prepared split is empty: {path}")
            n = len(lengths)
            median = (lengths[(n - 1) // 2] + lengths[n // 2]) / 2
            lines.append(f"| {source}/{path.stem} | {n} | {labels[0]} | {labels[1]} | {lengths[0]} | {median:g} | {lengths[-1]} |")
    lines += ["", "Text validity and label mapping are checked during preparation. Transformer token lengths and truncation rates still need measurement with each model's tokenizer."]
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports/dataset_profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved reports/dataset_profile.md")
