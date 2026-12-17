"""Independent standard-library audit for frozen target predictions."""
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

DATABASES = ('imdb', 'stats', 'genome', 'ergastf1')
POPULATIONS = ('unique-query', 'all-rows')
ARMS = ('SO-lambda0', 'SO-lambda1', 'ERM-lambda0', 'ERM-lambda1', 'ERM-control')


def validate_target_specs(plan):
    for name, path in plan['spec_files'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != plan[f'{name}_spec_sha256']:
            raise ValueError(f'Target protocol changed: {name}')


def percentile(values, point=.95):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * point
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def metrics(truth, prediction):
    if len(truth) != len(prediction) or not truth:
        raise ValueError('Invalid prediction population')
    errors = [abs(max(value, 0.) - math.log(max(target, 1.)))
              for target, value in zip(truth, prediction)]
    return {'n': len(truth), 'log_q95': percentile(errors),
            'q95': percentile([math.exp(error) for error in errors]),
            'log_mae': statistics.mean(errors)}


def validate_k100_adaptation(population_plan, rows, audit):
    """Recheck fixed support separation and the required 100 head-only steps."""
    support = population_plan['support']
    held_out_hashes = {row['query_hash'] for row in rows}
    if len(support['indices']) != 100 or len(support['query_hashes']) != 100:
        raise ValueError('K100 support must contain exactly 100 queries')
    if set(support['query_hashes']) & held_out_hashes:
        raise ValueError('K100 support query hash appears in held-out population')
    if (audit is None or audit.get('updates') != 100
            or audit.get('frozen_unchanged') is not True
            or audit.get('head_changed') is not True
            or audit.get('optimizer_steps') != [100] * len(audit.get('optimizer_steps', []))
            or not audit.get('optimizer_steps')):
        raise ValueError('K100 head-only adaptation audit failed')


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    plan = json.loads((root / 'target_plan.json').read_text())
    validate_target_specs(plan)
    selection_path = root / 'selection.json'
    if hashlib.sha256(selection_path.read_bytes()).hexdigest() != plan['selection_sha256']:
        raise ValueError('Source selection hash mismatch')
    selection = json.loads(selection_path.read_text())
    if selection['target_databases_read'] != []:
        raise ValueError('Source selection was not frozen before target access')
    rows = []
    for arm in ARMS:
        selected = plan['selected'][arm]
        checkpoint = root / selected['checkpoint']
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != selected['checkpoint_sha256']:
            raise ValueError(f'Checkpoint hash mismatch: {checkpoint}')
        chosen = (selection['selected_erm'] if arm == 'ERM-control'
                  else selection['selected_by_arm'][arm.replace('-', '_')])
        if (selected['checkpoint'] != chosen['checkpoint']
                or selected['checkpoint_sha256'] != chosen['checkpoint_sha256']):
            raise ValueError(f'Target checkpoint does not match source-only selection: {arm}')
        prediction = root / selected['prediction']
        if hashlib.sha256(prediction.read_bytes()).hexdigest() != selected['prediction_sha256']:
            raise ValueError(f'Prediction hash mismatch: {prediction}')
        with prediction.open(newline='', encoding='utf-8') as stream:
            source = list(csv.DictReader(stream))
        for database in DATABASES:
            for endpoint in plan['populations'][database]:
                for population in POPULATIONS:
                    cell = [row for row in source if row['database'] == database
                            and row['endpoint'] == endpoint and row['population'] == population]
                    expected = plan['populations'][database][endpoint][population]
                    if ([row['query_id'] for row in cell] != expected['query_ids']
                            or [row['query_hash'] for row in cell] != expected['query_hashes']
                            or [float(row['true_cardinality']) for row in cell]
                            != expected['true_cardinality']):
                        raise ValueError(f'Population identity mismatch: {arm}/{database}/{endpoint}/{population}')
                    if endpoint == 'K100':
                        validate_k100_adaptation(
                            plan['populations'][database][endpoint], cell,
                            plan['runtime_metrics'][arm][database][endpoint]['adaptation'])
                    calculated = metrics([float(row['true_cardinality']) for row in cell],
                                         [float(row['log_prediction']) for row in cell])
                    expected_metrics = plan['runtime_metrics'][arm][database][endpoint]['populations'][population]
                    for key, value in calculated.items():
                        if not math.isclose(value, expected_metrics[key], rel_tol=1e-10, abs_tol=1e-10):
                            raise ValueError(f'Metric mismatch: {arm}/{database}/{endpoint}/{population}/{key}')
                    rows.append({'arm': arm, 'database': database, 'endpoint': endpoint,
                                 'population': population, **calculated})
    main = [row for row in rows if row['population'] == 'unique-query']
    comparisons = {}
    for arm in ARMS[:-1]:
        comparisons[arm] = {
            'K0': [{'database': db,
                    'delta_log_q95': next(r['log_q95'] for r in main if r['arm'] == arm
                                          and r['database'] == db and r['endpoint'] == 'K0')
                    - next(r['log_q95'] for r in main if r['arm'] == 'ERM-control'
                           and r['database'] == db and r['endpoint'] == 'K0')}
                   for db in DATABASES],
            'K100': [{'database': db,
                      'delta_log_q95': next(r['log_q95'] for r in main if r['arm'] == arm
                                            and r['database'] == db and r['endpoint'] == 'K100')
                      - next(r['log_q95'] for r in main if r['arm'] == 'ERM-control'
                             and r['database'] == db and r['endpoint'] == 'K100')}
                     for db in ('stats', 'ergastf1')],
        }
        comparisons[arm]['K0_any_win'] = any(item['delta_log_q95'] < 0 for item in comparisons[arm]['K0'])
        comparisons[arm]['K0_macro_delta_log_q95'] = statistics.mean(
            item['delta_log_q95'] for item in comparisons[arm]['K0'])
    result = {'status': 'independently-recomputed', 'rows': rows, 'comparisons': comparisons,
              'target_databases_read': list(DATABASES),
              'limitations': ['目标库曾在历史实验中观察，本轮为探索性评估。']}
    (root / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({'status': result['status'], 'metric_cells': len(rows)}))


if __name__ == '__main__':
    main()
