"""Tests for K100 support identity and target protocol file binding."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from evaluate_target import validate_support_population, validate_spec_bindings


class TargetProtocolTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{'id': f'q{i:03}', 'query_hash': f'h{i:03}'} for i in range(102)]
        self.cards = [[float(10 + i)] for i in range(102)]
        self.support = {'indices': list(range(100)),
                        'query_ids': [f'q{i:03}' for i in range(100)],
                        'query_hashes': [f'h{i:03}' for i in range(100)],
                        'true_cardinality': [float(10 + i) for i in range(100)]}
        self.heldout = {'indices': [100, 101], 'query_ids': ['q100', 'q101'],
                        'query_hashes': ['h100', 'h101'],
                        'true_cardinality': [110.0, 111.0]}

    def test_accepts_bound_disjoint_support_population(self):
        validate_support_population(self.support, self.heldout, self.rows, self.cards)

    def test_rejects_support_hash_in_heldout(self):
        heldout = dict(self.heldout, query_hashes=['h000', 'h101'])
        with self.assertRaises(ValueError):
            validate_support_population(self.support, heldout, self.rows, self.cards)

    def test_rejects_support_identity_mismatch(self):
        support = dict(self.support, true_cardinality=[11.0])
        with self.assertRaises(ValueError):
            validate_support_population(support, self.heldout, self.rows, self.cards)

    def test_rejects_changed_bound_spec_file(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = Path(directory) / 'spec.json'
            spec.write_text('frozen')
            digest = hashlib.sha256(spec.read_bytes()).hexdigest()
            plan = {'spec_files': {'k0': str(spec), 'k100': str(spec)},
                    'k0_spec_sha256': digest, 'k100_spec_sha256': digest}
            validate_spec_bindings(plan)
            spec.write_text('changed')
            with self.assertRaises(ValueError):
                validate_spec_bindings(plan)


if __name__ == '__main__':
    unittest.main()
