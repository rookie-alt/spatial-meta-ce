"""Source-only selection for K0 training and ERM baseline checkpoints."""
import ast
import hashlib
import json
import math
import struct
import sys
import zipfile
from pathlib import Path

SEEDS = (42, 43, 44)
INITIALIZATIONS = ('SO', 'ERM')
LAMBDAS = (0, 1)
STEPS = (2000, 3000, 4000)
DATABASES = ('chembl', 'legalacts', 'telstra')
SELECTION_ARMS = ('SO-lambda0', 'SO-lambda1', 'ERM-lambda0', 'ERM-lambda1', 'ERM-control')


def validate_candidate_inventory(root):
    """Accept complete immutable candidates only after the sequential queue exits."""
    root = Path(root)
    if (root / 'selection.json').exists():
        raise FileExistsError('selection.json exists, refusing to overwrite source selection')
    required = []
    for initialization in INITIALIZATIONS:
        for weight in LAMBDAS:
            for seed in SEEDS:
                for step in STEPS:
                    prefix = f'{seed}{initialization}-lambda{weight}-{step}'
                    required.extend((f'{prefix}.pt', f'{prefix}.npz'))
    for seed in SEEDS:
        for step in STEPS:
            prefix = f'{seed}ERM-control-{step}'
            required.extend((f'{prefix}.pt', f'{prefix}.npz'))
        for arm in SELECTION_ARMS:
            required.extend((f'{seed}{arm}.exit', f'{seed}{arm}.launcher.exit',
                             f'{seed}{arm}.log'))
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError('Incomplete source candidate inventory: ' + ', '.join(missing))
    if not (root / 'launch.exit').is_file():
        raise FileNotFoundError('Sequential training queue has no launch.exit receipt')
    failures = []
    for seed in SEEDS:
        for arm in SELECTION_ARMS:
            for receipt in (f'{seed}{arm}.exit', f'{seed}{arm}.launcher.exit'):
                if (root / receipt).read_text().strip() != '0':
                    failures.append(receipt)
    if failures:
        raise RuntimeError('Training runs failed: ' + ', '.join(failures))
    return {'meta_checkpoints': len(SEEDS) * len(INITIALIZATIONS) * len(LAMBDAS) * len(STEPS),
            'erm_control_checkpoints': len(SEEDS) * len(STEPS),
            'completed_runs': len(SEEDS) * len(SELECTION_ARMS)}


def read_array(archive, key):
    raw = archive.read(key + '.npy')
    if raw[:8] != b'\x93NUMPY\x01\x00':
        raise ValueError('Unexpected array format: ' + key)
    end = 10 + int.from_bytes(raw[8:10], 'little')
    header = ast.literal_eval(raw[10:end].decode('ascii'))
    if header['shape'] != (5120,) or header['descr'] != '<f4':
        raise ValueError('Unexpected array shape: ' + key)
    return struct.unpack('<5120f', raw[end:])


def percentile(values, point=.95):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * point
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def score_file(path):
    database_scores = []
    with zipfile.ZipFile(path) as archive:
        for database in DATABASES:
            truth = read_array(archive, database + '_y')[1024:]
            prediction = read_array(archive, database + '_pre')[1024:]
            errors = [abs(max(pred, 0.) - target) for pred, target in zip(prediction, truth)]
            database_scores.append(percentile(errors))
    return sum(database_scores) / len(database_scores), database_scores


def candidates(root):
    rows = []
    for initialization in INITIALIZATIONS:
        for weight in LAMBDAS:
            for seed in SEEDS:
                for step in STEPS:
                    prefix = f'{seed}{initialization}-lambda{weight}-{step}'
                    path = root / f'{prefix}.npz'
                    score, per_database = score_file(path)
                    checkpoint = root / f'{prefix}.pt'
                    checkpoint_state = __import__('torch').load(checkpoint, weights_only=False,
                                                                 map_location='cpu')
                    expected_identity = {'seed': seed, 'initialization': initialization,
                                         'lambda_before': weight, 'global_step': step,
                                         'optimizer_step': step - 1000, 'optimizer_reset': True}
                    if any(checkpoint_state.get(key) != value
                           for key, value in expected_identity.items()):
                        raise ValueError(f'Checkpoint identity mismatch: {checkpoint}')
                    rows.append({'initialization': initialization, 'lambda_before': weight,
                                 'seed': seed, 'step': step, 'file': path.name,
                                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'checkpoint': checkpoint.name,
                                 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                 'checkpoint_identity': {key: checkpoint_state[key] for key in
                                                         ('seed', 'initialization', 'lambda_before',
                                                          'global_step', 'optimizer_step', 'optimizer_reset')},
                                 'macro_log_q95': score,
                                 'database_log_q95': dict(zip(DATABASES, per_database))})
    return rows


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    validate_candidate_inventory(root)
    rows = candidates(root)
    selected_by_arm = {}
    for initialization in INITIALIZATIONS:
        for weight in LAMBDAS:
            arm = f'{initialization}_lambda{weight}'
            selected_by_arm[arm] = min(
                (row for row in rows if row['initialization'] == initialization
                 and row['lambda_before'] == weight), key=lambda row: row['macro_log_q95'])
    erm_files = []
    # Fresh-Adam ERM controls use the same tasks, checkpoints and K0 source panel.
    for seed in SEEDS:
        for step in STEPS:
            path = root / f'{seed}ERM-control-{step}.npz'
            score, per_database = score_file(path)
            checkpoint = root / f'{seed}ERM-control-{step}.pt'
            state = __import__('torch').load(checkpoint, weights_only=False, map_location='cpu')
            expected_identity = {'seed': seed, 'initialization': 'ERM', 'global_step': step,
                                 'optimizer_step': step - 1000, 'optimizer_reset': True}
            if any(state.get(key) != value for key, value in expected_identity.items()):
                raise ValueError(f'ERM-control checkpoint identity mismatch: {checkpoint}')
            erm_files.append({'initialization': 'ERM', 'lambda_before': None, 'seed': seed,
                              'step': step, 'file': path.name,
                              'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'checkpoint': checkpoint.name,
                              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                              'checkpoint_identity': {key: state[key] for key in
                                                      ('seed', 'initialization', 'global_step',
                                                       'optimizer_step', 'optimizer_reset')},
                              'macro_log_q95': score,
                              'database_log_q95': dict(zip(DATABASES, per_database))})
    payload = {'protocol': 'k0-source-only-selection-v1', 'selection_use': 'source-validation-only',
               'target_databases_read': [], 'candidate_rule': 'minimum macro K0 unique-query logQ95 '
               'over three source databases, candidates are post-initialization global steps 2000, '
               '3000 and 4000', 'meta_candidates': rows,
               'selected_by_arm': selected_by_arm,
               'selected_meta': min(rows, key=lambda row: row['macro_log_q95']),
               'erm_candidates': erm_files,
               'selected_erm': min(erm_files, key=lambda row: row['macro_log_q95'])}
    path = root / 'selection.json'
    path.write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(json.dumps({'selected_meta': payload['selected_meta'],
                      'selected_erm': payload['selected_erm']}, indent=2))


if __name__ == '__main__':
    main()
