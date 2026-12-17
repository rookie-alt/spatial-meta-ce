"""Tests for the bounded parallel runner inventory and duplicate prevention."""
import tempfile
import unittest
import threading
import time
from pathlib import Path
from unittest import mock

from launch_parallel import (completed_run_ready, concurrent_run_batch, finish_adopted_run,
                             next_batch_path, pending_jobs, process_stat)


class PendingJobTests(unittest.TestCase):
    def make_root(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return Path(temporary.name)

    def test_returns_all_jobs_when_output_is_empty(self):
        root = self.make_root()
        jobs = pending_jobs(root, adopted={'42SO-lambda1'})
        self.assertEqual(len(jobs), 14)
        self.assertNotIn('42SO-lambda1', jobs)

    def test_batch_path_skips_existing_attempt_records(self):
        root = self.make_root()
        (root / 'parallel-batch-20261217.jsonl').touch()
        (root / 'parallel-batch-20261217-02.jsonl').touch()
        self.assertEqual(next_batch_path(root).name, 'parallel-batch-20261217-03.jsonl')

    def test_skips_successfully_receipted_run(self):
        root = self.make_root()
        (root / '42SO-lambda0.exit').write_text('0\n')
        (root / '42SO-lambda0.launcher.exit').write_text('0\n')
        (root / '42SO-lambda0-2000.pt').touch()
        (root / '42SO-lambda0-2000.npz').touch()
        (root / '42SO-lambda0-2000.json').touch()
        (root / '42SO-lambda0-3000.pt').touch()
        (root / '42SO-lambda0-3000.npz').touch()
        (root / '42SO-lambda0-3000.json').touch()
        (root / '42SO-lambda0-4000.pt').touch()
        (root / '42SO-lambda0-4000.npz').touch()
        (root / '42SO-lambda0-4000.json').touch()
        jobs = pending_jobs(root, adopted={'42SO-lambda1'})
        self.assertNotIn('42SO-lambda0', jobs)
        self.assertEqual(len(jobs), 13)

    def test_skips_explicitly_adopted_running_run(self):
        root = self.make_root()
        (root / '42ERM-lambda0.log').write_text('running\n')
        jobs = pending_jobs(root, adopted={'42SO-lambda1'}, active={'42ERM-lambda0': 1234})
        self.assertNotIn('42ERM-lambda0', jobs)
        self.assertEqual(len(jobs), 13)

    def test_verified_active_run_can_have_completion_receipt_without_launcher_receipt(self):
        root = self.make_root()
        arm = '42ERM-lambda0'
        (root / f'{arm}.log').write_text('finishing\n')
        (root / f'{arm}.exit').write_text('0\n')
        for step in (2000, 3000, 4000):
            for suffix in ('pt', 'npz', 'json'):
                (root / f'{arm}-{step}.{suffix}').touch()
        jobs = pending_jobs(root, adopted={'42SO-lambda1'}, active={arm: {'pid': 1}})
        self.assertNotIn(arm, jobs)

    def test_does_not_adopt_log_without_verified_active_process(self):
        root = self.make_root()
        (root / '42ERM-lambda0.log').write_text('stale\n')
        with self.assertRaises(RuntimeError):
            pending_jobs(root, adopted={'42SO-lambda1'}, active={})

    def test_records_successful_adopted_run_after_outputs_exist(self):
        root = self.make_root()
        arm = '42ERM-lambda0'
        (root / f'{arm}.exit').write_text('0\n')
        for step in (2000, 3000, 4000):
            for suffix in ('pt', 'npz', 'json'):
                (root / f'{arm}-{step}.{suffix}').touch()
        identity = {'pid': 1234, 'starttime': '99', 'command': [], 'cwd': str(root)}
        rc = finish_adopted_run(root, arm, identity, returncode=0)
        self.assertEqual(rc, 0)
        self.assertEqual((root / f'{arm}.launcher.exit').read_text(), '0\n')

    def test_records_successful_adopted_run_after_process_has_exited(self):
        root = self.make_root()
        arm = '42ERM-lambda0'
        (root / f'{arm}.exit').write_text('0\n')
        for step in (2000, 3000, 4000):
            for suffix in ('pt', 'npz', 'json'):
                (root / f'{arm}-{step}.{suffix}').touch()
        identity = {'pid': 987654321, 'starttime': '99', 'command': [], 'cwd': str(root)}
        rc = finish_adopted_run(root, arm, identity)
        self.assertEqual(rc, 0)
        self.assertEqual((root / f'{arm}.launcher.exit').read_text(), '0\n')

    def test_completed_run_can_be_reconciled_after_process_verification_race(self):
        root = self.make_root()
        arm = '42ERM-lambda0'
        (root / f'{arm}.exit').write_text('0\n')
        for step in (2000, 3000, 4000):
            for suffix in ('pt', 'npz', 'json'):
                (root / f'{arm}-{step}.{suffix}').touch()
        self.assertTrue(completed_run_ready(root, arm))

    def test_process_stat_reports_disappeared_process_as_exited(self):
        with mock.patch('pathlib.Path.read_text', side_effect=FileNotFoundError):
            self.assertIsNone(process_stat(987654321, '99'))

    def test_pending_jobs_start_while_adopted_run_is_still_active(self):
        root = self.make_root()
        adopted_started = threading.Event()
        pending_started = threading.Event()
        release_adopted = threading.Event()
        active = {'42ERM-lambda0': {'pid': 123, 'starttime': '1', 'command': [], 'cwd': str(root)}}
        jobs = [(43, 'SO', 0, False, '43SO-lambda0')]

        def fake_adopt(root_arg, name, identity):
            adopted_started.set()
            if not pending_started.wait(2):
                raise AssertionError('pending job was blocked behind adopted run')
            release_adopted.wait(2)
            return 0

        def fake_run(root_arg, job, manifest_sha, py):
            pending_started.set()
            release_adopted.set()
            return job[-1], 0

        results = concurrent_run_batch(root, jobs, active, 2, 'digest', 'python',
                                       run_fn=fake_run, adopted_fn=fake_adopt)
        self.assertTrue(adopted_started.is_set())
        self.assertTrue(pending_started.is_set())
        self.assertEqual(set(results['results']), {'42ERM-lambda0', '43SO-lambda0'})

    def test_active_adopted_run_reserves_one_worker_from_fresh_jobs(self):
        root = self.make_root()
        adopted_started = threading.Event()
        release_adopted = threading.Event()
        lock = threading.Lock()
        state = {'active_waiters': 0, 'running_jobs': 0, 'maximum_total': 0}
        active = {'42ERM-lambda0': {'pid': 123, 'starttime': '1', 'command': [], 'cwd': str(root)}}
        jobs = [(43, 'SO', 0, False, f'43SO-lambda{i}') for i in range(4)]

        def update_maximum():
            total = state['active_waiters'] + state['running_jobs']
            state['maximum_total'] = max(state['maximum_total'], total)
            if total > 3:
                raise AssertionError(f'parallel limit exceeded: {total}')

        def fake_adopt(root_arg, name, identity):
            with lock:
                state['active_waiters'] += 1
                update_maximum()
            adopted_started.set()
            if not release_adopted.wait(2):
                raise AssertionError('fresh jobs did not start while adopted run waited')
            with lock:
                state['active_waiters'] -= 1
            return 0

        def fake_run(root_arg, job, manifest_sha, py):
            if not adopted_started.wait(1):
                raise AssertionError('adopted waiter did not reserve capacity first')
            with lock:
                state['running_jobs'] += 1
                update_maximum()
                if state['running_jobs'] >= 2:
                    release_adopted.set()
            time.sleep(0.02)
            with lock:
                state['running_jobs'] -= 1
            return job[-1], 0

        result = concurrent_run_batch(root, jobs, active, 3, 'digest', 'python',
                                      run_fn=fake_run, adopted_fn=fake_adopt)
        self.assertFalse(result['failures'])
        self.assertLessEqual(state['maximum_total'], 3)

    def test_rejects_active_runs_above_parallel_limit(self):
        with self.assertRaises(ValueError):
            concurrent_run_batch(Path('.'), [], {'run-a': {}, 'run-b': {}}, 1, 'digest', 'python')

    def test_rejects_outputs_without_success_receipts(self):
        root = self.make_root()
        (root / '42SO-lambda0-2000.pt').touch()
        with self.assertRaises(RuntimeError):
            pending_jobs(root, adopted={'42SO-lambda1'})

    def test_rejects_failed_or_inconsistent_receipts(self):
        root = self.make_root()
        (root / '42SO-lambda0.exit').write_text('0\n')
        (root / '42SO-lambda0.launcher.exit').write_text('1\n')
        with self.assertRaises(RuntimeError):
            pending_jobs(root, adopted={'42SO-lambda1'})


if __name__ == '__main__':
    unittest.main()
