"""Protect the official category-transfer partition and conflict handling."""
import unittest
from prompt_detection.categories import partition


def row(identifier, text, split, category, label='malicious'):
    return dict(id=identifier, prompt=text, split=split, category=category, label=label, language='en')


class CategoryTests(unittest.TestCase):
    def test_held_out_category_never_enters_training(self):
        train, test, removed = partition([
            row('1', 'known attack', 'train', 'direct_override'),
            row('2', 'normal train', 'train', 'qa', 'benign'),
            row('3', 'encoded attack', 'test', 'obfuscation'),
            row('4', 'normal test', 'test', 'qa', 'benign'),
        ])
        self.assertEqual({r['category'] for r in train}, {'direct_override', 'qa'})
        self.assertFalse(next(r for r in test if r['id'] == '3')['category_seen_in_training'])
        self.assertEqual(removed, [])

    def test_duplicate_development_copy_and_conflicting_labels_excluded(self):
        train, test, removed = partition([
            row('1', 'attack', 'train', 'direct_override'),
            row('2', 'normal train', 'train', 'qa', 'benign'),
            row('3', 'duplicate attack', 'train', 'direct_override'),
            row('4', ' DUPLICATE ATTACK ', 'test', 'direct_override'),
            row('5', 'normal test', 'test', 'qa', 'benign'),
            row('6', 'ambiguous', 'train', 'direct_override'),
            row('7', 'ambiguous', 'test', 'qa', 'benign'),
        ])
        self.assertEqual({r['id'] for r in train}, {'1', '2'})
        self.assertEqual({r['id'] for r in test}, {'4', '5'})
        self.assertEqual(len(removed), 3)
