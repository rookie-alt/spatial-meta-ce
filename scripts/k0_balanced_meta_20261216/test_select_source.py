"""Tests for complete, immutable source-selection input inventories."""
import tempfile
import unittest
from pathlib import Path

from select_source import validate_candidate_inventory


class CandidateInventoryTests(unittest.TestCase):
    def populate_complete_inventory(self, root):
        seeds = (42, 43, 44)
        steps = (2000, 3000, 4000)
        for seed in seeds:
            for initialization, weights in (('SO', (0, 1)), ('ERM', (0, 1))):
                for weight in weights:
                    for step in steps:
                        prefix = f'{seed}{initialization}-lambda{weight}-{step}'
                        for suffix in ('pt', 'npz'):
                            (root / f'{prefix}.{suffix}').touch()
                arm = f'{seed}{initialization}-lambda0' if initialization == 'ERM' else None
                if arm is not None:
                    (root / f'{arm}.exit').touch()
                    (root / f'{arm}.launcher.exit').touch()
            for step in steps:
                prefix = f'{seed}ERM-control-{step}'
                for suffix in ('pt', 'npz'):
                    (root / f'{prefix}.{suffix}').touch()
            for arm in ('SO-lambda0', 'SO-lambda1', 'ERM-lambda0', 'ERM-lambda1', 'ERM-control'):
                (root / f'{seed}{arm}.log').touch()
                (root / f'{seed}{arm}.exit').write_text('0')
                (root / f'{seed}{arm}.launcher.exit').write_text('0')
        (root / 'launch.exit').touch()

    def test_complete_candidate_files_are_accepted_for_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.populate_complete_inventory(root)
            summary = validate_candidate_inventory(root)
            self.assertEqual(summary['meta_checkpoints'], 36)
            self.assertEqual(summary['erm_control_checkpoints'], 9)
            self.assertEqual(summary['completed_runs'], 15)

    def test_incomplete_candidate_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.populate_complete_inventory(root)
            (root / '42SO-lambda0-2000.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                validate_candidate_inventory(root)

    def test_existing_selection_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.populate_complete_inventory(root)
            (root / 'selection.json').write_text('{}')
            with self.assertRaises(FileExistsError):
                validate_candidate_inventory(root)


if __name__ == '__main__':
    unittest.main()
