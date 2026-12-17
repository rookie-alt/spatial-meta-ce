"""Bounded deterministic launcher for the remaining independent CPU runs."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SEEDS = (42, 43, 44)
JOBS = tuple((seed, initialization, weight, False)
             for seed in SEEDS
             for initialization, weight in (('SO', 0), ('SO', 1), ('ERM', 0), ('ERM', 1))) + tuple(
                 (seed, 'ERM', 0, True) for seed in SEEDS)


def arm_name(seed, initialization, weight, erm_control):
    return f'{seed}ERM-control' if erm_control else f'{seed}{initialization}-lambda{weight}'


def pending_jobs(root, adopted=(), active=None):
    root = Path(root)
    adopted = set(adopted)
    active = dict(active or {})
    pending = []
    for seed, initialization, weight, erm_control in JOBS:
        name = arm_name(seed, initialization, weight, erm_control)
        if name in adopted:
            continue
        if name in active:
            continue
        run_receipt = root / f'{name}.exit'
        launcher_receipt = root / f'{name}.launcher.exit'
        outputs = [root / f'{name}-{step}.{suffix}'
                   for step in (2000, 3000, 4000) for suffix in ('pt', 'npz', 'json')]
        present = [path for path in outputs if path.exists()]
        if run_receipt.exists() or launcher_receipt.exists() or present:
            if not (run_receipt.is_file() and launcher_receipt.is_file()
                    and run_receipt.read_text().strip() == '0'
                    and launcher_receipt.read_text().strip() == '0'
                    and all(path.is_file() for path in outputs)):
                raise RuntimeError(f'Existing partial, failed, or inconsistent run {name}')
            continue
        if not (root / f'{name}.log').exists():
            pending.append((seed, initialization, weight, erm_control, name))
        else:
            raise RuntimeError(f'Log exists without run receipts or checkpoints for {name}')
    return pending


def verify_active_process(name, pid, root):
    """Confirm the adopted PID really runs this arm from this experiment root."""
    proc = Path('/proc') / str(pid)
    if not proc.exists() or os.readlink(proc / 'cwd') != str(Path(root)):
        raise RuntimeError(f'Cannot adopt {name}, process cwd or PID mismatch')
    command = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').split()
    if (len(command) < 4 or command[0] != '/home/liushuaixi/weilin/module26-runtime/venv/bin/python'
            or command[1:3] != ['-B', 'train.py']):
        raise RuntimeError(f'Cannot adopt {name}, command identity mismatch')
    if name.endswith('ERM-control'):
        expected_tail = [name[:2], 'ERM', '0', '--erm-control']
    else:
        expected_tail = [name[:2], name[2:5], name.split('-lambda', 1)[1]]
    actual = command[command.index('train.py') + 1:]
    if actual != expected_tail:
        raise RuntimeError(f'Cannot adopt {name}, arguments mismatch: {actual}')
    return {'pid': int(pid), 'starttime': (proc / 'stat').read_text().split()[21],
            'command': command, 'cwd': str(root)}


def process_stat(pid, expected_starttime):
    """Return a verified /proc stat row, or None when the process has exited."""
    path = Path('/proc') / str(pid) / 'stat'
    try:
        fields = path.read_text().split()
    except FileNotFoundError:
        return None
    if len(fields) < 22 or fields[21] != expected_starttime:
        raise RuntimeError(f'Adopted PID reused or has invalid stat while waiting: {pid}')
    return fields


def completed_run_ready(root, name):
    """Check whether an adopted run finished before the supervisor could verify it."""
    root = Path(root)
    run_exit = root / f'{name}.exit'
    if not run_exit.is_file() or run_exit.read_text().strip() != '0':
        return False
    if (root / f'{name}.launcher.exit').exists():
        return False
    return all((root / f'{name}-{step}.{suffix}').is_file()
               for step in (2000, 3000, 4000)
               for suffix in ('pt', 'npz', 'json'))


def finish_adopted_run(root, name, identity, returncode=None):
    """Wait for a verified adopted trainer and bind its resulting artifacts."""
    root = Path(root)
    pid = identity['pid']
    proc = Path('/proc') / str(pid)
    if returncode is None:
        while True:
            stat = process_stat(pid, identity['starttime'])
            if stat is None or stat[2] == 'Z':
                break
            time.sleep(30)
        time.sleep(1)
        rc = 0 if ((root / f'{name}.exit').is_file()
                   and (root / f'{name}.exit').read_text().strip() == '0') else 1
    else:
        rc = returncode
    if not (root / f'{name}.exit').is_file() or (root / f'{name}.exit').read_text().strip() != '0':
        rc = 1
    for step in (2000, 3000, 4000):
        for suffix in ('pt', 'npz', 'json'):
            if not (root / f'{name}-{step}.{suffix}').is_file():
                rc = 1
    if (root / f'{name}.launcher.exit').exists():
        raise FileExistsError(f'Adopted run acquired an unexpected launcher receipt: {name}')
    (root / f'{name}.launcher.exit').write_text(f'{rc}\n')
    (root / f'{name}.launcher.json').write_text(json.dumps(
        {'arm': name, 'returncode': rc, 'adopted_process': identity}, indent=2))
    return rc


def run_job(root, job, manifest_sha, py):
    seed, initialization, weight, erm_control, name = job
    root = Path(root)
    log = root / f'{name}.log'
    command = ([py, '-B', 'train.py', str(seed), 'ERM', '0', '--erm-control'] if erm_control else
               [py, '-B', 'train.py', str(seed), initialization, str(weight)])
    with log.open('xb') as stream:
        result = subprocess.run(command, cwd=root, env={**__import__('os').environ,
                                     'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'},
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    run_exit = root / f'{name}.exit'
    launcher_exit = root / f'{name}.launcher.exit'
    run_exit.write_text(f'{result.returncode}\n')
    launcher_exit.write_text(f'{result.returncode}\n')
    evidence = {'arm': name, 'returncode': result.returncode,
                'manifest_sha256': manifest_sha, 'command': command}
    (root / f'{name}.launcher.json').write_text(json.dumps(evidence, indent=2))
    return name, result.returncode


def concurrent_run_batch(root, jobs, active, limit, manifest_sha, py,
                        run_fn=run_job, adopted_fn=finish_adopted_run):
    """Run fresh jobs and wait for adopted jobs concurrently under one CPU limit."""
    if len(active) > limit:
        raise ValueError('Active adopted runs exceed the configured parallel limit')
    failures = []
    results = {}
    with ThreadPoolExecutor(max_workers=limit) as executor:
        futures = {}
        # Submit adopted-run waiters first so they reserve capacity before fresh trainers start.
        for name, identity in active.items():
            futures[executor.submit(adopted_fn, root, name, identity)] = ('adopted', name)
        for job in jobs:
            futures[executor.submit(run_fn, root, job, manifest_sha, py)] = job
        for future in as_completed(futures):
            job = futures[future]
            if isinstance(job, tuple) and len(job) == 2 and job[0] == 'adopted':
                name = job[1]
                rc = future.result()
            else:
                name, rc = future.result()
            results[name] = rc
            if rc:
                failures.append(name)
    return {'results': results, 'failures': failures}


def next_batch_path(root, prefix='parallel-batch-20261217'):
    root = Path(root)
    for suffix in range(1, 100):
        label = prefix if suffix == 1 else f'{prefix}-{suffix:02d}'
        path = root / f'{label}.jsonl'
        if (not path.exists() and not (root / f'{label}.exit').exists()
                and not (root / f'{label}.finished').exists()):
            return path
    raise FileExistsError('No unused parallel batch evidence name remains')


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else '/home/liushuaixi/weilin/k0-balanced-meta-20261216')
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if not 1 <= limit <= 8:
        raise ValueError('parallel limit must be from 1 to 8')
    manifest = json.loads((root / 'manifest.json').read_text())
    import hashlib
    for filename, digest in manifest['files'].items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen source mismatch: {filename}')
    if manifest['p2_inputs_sha256'] != hashlib.sha256(
            Path('/home/liushuaixi/weilin/p2-4000-20261215/inputs.json').read_bytes()).hexdigest():
        raise ValueError('P2 task inventory changed')
    adopted = {'42SO-lambda0', '42SO-lambda1'}
    active_name = '42ERM-lambda0'
    try:
        active = {active_name: verify_active_process(active_name, 3335618, root)}
    except Exception:
        existing_rc = (root / f'{active_name}.launcher.exit')
        if existing_rc.exists() and existing_rc.read_text().strip() == '0':
            active = {}
        elif completed_run_ready(root, active_name):
            identity = {'pid': 3335618, 'starttime': None, 'command': [],
                        'cwd': str(root), 'reconciled_after_process_exit': True}
            if finish_adopted_run(root, active_name, identity, returncode=0):
                raise RuntimeError(f'Completed adopted run failed artifact reconciliation: {active_name}')
            active = {}
        else:
            raise
    jobs = pending_jobs(root, adopted, active)
    if not jobs:
        print(json.dumps({'status': 'no-pending-runs'}))
        return
    batch = next_batch_path(root)
    batch_label = batch.stem
    with batch.open('xb') as stream:
        for seed, initialization, weight, erm_control, name in jobs:
            stream.write((json.dumps({'arm': name, 'seed': seed, 'initialization': initialization,
                                      'lambda_before': weight, 'erm_control': erm_control}) + '\n').encode())
    py = '/home/liushuaixi/weilin/module26-runtime/venv/bin/python'
    outcome = concurrent_run_batch(
        root, jobs, active, limit,
        hashlib.sha256((root / 'manifest.json').read_bytes()).hexdigest(), py)
    failures = outcome['failures']
    for name, returncode in outcome['results'].items():
        print(json.dumps({'arm': name, 'returncode': returncode,
                          'adopted': name in active}), flush=True)
    (root / f'{batch_label}.exit').write_text('1\n' if failures else '0\n')
    (root / f'{batch_label}.finished').write_text(__import__('time').strftime('%Y-%m-%dT%H:%M:%S%z') + '\n')
    if failures:
        raise SystemExit('Failed runs: ' + ', '.join(failures))


if __name__ == '__main__':
    main()
