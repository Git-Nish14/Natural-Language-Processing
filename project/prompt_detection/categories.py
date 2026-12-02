"""Evaluate category transfer on Mirza Akhi's official held-out split."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from .classical import fit
from .common import environment, read_config, save_rows
from .data import ROOT, digest, normalized, write_json
from .workflow import prediction_records, summarize


def partition(rows):
    """Preserve source partitions; remove development copies of held-out text."""
    groups = defaultdict(list)
    for row in rows:
        if row['split'] not in {'train', 'test'} or row['label'] not in {'benign', 'malicious'}:
            raise ValueError('Unexpected source split or label.')
        if not row['prompt'].strip() or not row['category'].strip():
            raise ValueError('Missing text or source category.')
        groups[normalized(row['prompt'])].append(row)
    kept, removed = [], []
    for group in groups.values():
        if len({r['label'] for r in group}) > 1:
            removed.extend({'id': r['id'], 'reason': 'conflicting_labels'} for r in group)
            continue
        ordered = sorted(group, key=lambda r: (r['split'] != 'test', r['id']))
        kept.append(ordered[0])
        removed.extend({'id': r['id'], 'reason': 'normalized_duplicate',
                        'kept_id': ordered[0]['id']} for r in ordered[1:])
    converted = [{'id': r['id'], 'text': r['prompt'], 'label': int(r['label'] == 'malicious'),
                  'category': r['category'], 'split': r['split'], 'language': r['language']}
                 for r in sorted(kept, key=lambda r: r['id'])]
    training = [r for r in converted if r['split'] == 'train']
    test = [r for r in converted if r['split'] == 'test']
    if {r['label'] for r in training} != {0, 1} or {r['label'] for r in test} != {0, 1}:
        raise ValueError('Both partitions must contain both labels.')
    assert not {normalized(r['text']) for r in training} & {normalized(r['text']) for r in test}
    seen = {r['category'] for r in training if r['label'] == 1}
    for r in test:
        r['category_seen_in_training'] = r['category'] in seen
    return training, test, removed


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=['tfidf', 'word2vec'], default=['tfidf', 'word2vec'])
    args = parser.parse_args()
    source = ROOT / 'data/raw/mirza'
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    for item in manifest['files']:
        if digest((source / item['path']).read_bytes()) != item['sha256']:
            raise ValueError('Source checksum mismatch: ' + item['path'])
    with (source / 'prompt_injection_dataset.csv').open(encoding='utf-8-sig', newline='') as f:
        raw = list(csv.DictReader(f))
    training, test, removed = partition(raw)
    output = ROOT / 'results/category_transfer'
    output.mkdir(parents=True, exist_ok=True)
    # Separate from the frozen S-Labs data snapshot used by the original experiment.
    save_rows(output / 'train.jsonl', training)
    save_rows(output / 'test.jsonl', test)
    save_rows(output / 'exclusions.jsonl', removed)
    summary = {'source_revision': manifest['revision'], 'environment': environment(),
               'protocol': 'Official train/test split; fixed seed 42 and threshold 0.5; no test tuning.',
               'raw_rows': len(raw), 'training_rows': len(training), 'test_rows': len(test),
               'excluded_rows': len(removed), 'models': {}}
    for name in args.models:
        config = read_config(name)
        model = fit(name, training, config)
        records = prediction_records(test, model.predict_proba([r['text'] for r in test])[:, 1].tolist(), 0.5)
        save_rows(output / (name + '_predictions.jsonl'), records)
        by_category = summarize(records)['by_category']
        attacks = [r for r in records if r['label'] == 1]
        summary['models'][name] = {
            'config': config, 'overall': summarize(records),
            'seen_attacks': summarize([r for r in attacks if r['category_seen_in_training']]),
            'unseen_attacks': summarize([r for r in attacks if not r['category_seen_in_training']]),
            'category_counts_train': dict(Counter(r['category'] for r in training)),
            'by_category': by_category,
        }
        print(name, json.dumps({k: summary['models'][name][k] for k in ['seen_attacks', 'unseen_attacks']}), flush=True)
        write_json(output / 'summary.json', summary)


if __name__ == '__main__':
    main()
