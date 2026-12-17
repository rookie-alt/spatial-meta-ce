"""Protocol checks for the independent target-result audit."""
import unittest

from audit import validate_k100_adaptation


class K100AuditTests(unittest.TestCase):
    def plan_and_rows(self, support_hash='support-hash', query_hash='heldout-hash'):
        plan = {'support': {'indices': list(range(100)),
                            'query_hashes': [f's-{i}' for i in range(100)]}}
        rows = [{'query_hash': f'q-{i}'} for i in range(10)]
        plan['support']['query_hashes'][0] = support_hash
        rows[0]['query_hash'] = query_hash
        return plan, rows

    def valid_adaptation(self):
        return {'updates': 100, 'optimizer_steps': [100] * 3,
                'frozen_unchanged': True, 'head_changed': True}

    def test_accepts_disjoint_population_and_complete_adaptation(self):
        plan, rows = self.plan_and_rows()
        validate_k100_adaptation(plan, rows, self.valid_adaptation())

    def test_rejects_support_hash_in_held_out_population(self):
        plan, rows = self.plan_and_rows(support_hash='duplicate', query_hash='duplicate')
        with self.assertRaises(ValueError):
            validate_k100_adaptation(plan, rows, self.valid_adaptation())

    def test_rejects_incomplete_adaptation(self):
        plan, rows = self.plan_and_rows()
        audit = self.valid_adaptation()
        audit['updates'] = 99
        with self.assertRaises(ValueError):
            validate_k100_adaptation(plan, rows, audit)


if __name__ == '__main__':
    unittest.main()
