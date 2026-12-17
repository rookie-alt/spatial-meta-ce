"""Evaluate source-frozen checkpoints on fixed K0 and K100 target endpoints."""
import csv
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

BASE = Path('/home/liushuaixi/weilin')
ROOT = BASE / 'k0-balanced-meta-20261216'
K0 = BASE / 'two-stage-readout-evaluation-recovery-20261207'
K100 = BASE / 'readout-head-k100-20261208'
P1 = BASE / 'p1-1000-20261215'
ARMS = ('SO-lambda0', 'SO-lambda1', 'ERM-lambda0', 'ERM-lambda1', 'ERM-control')
DATABASES = ('imdb', 'stats', 'genome', 'ergastf1')
K100_DATABASES = ('stats', 'ergastf1')
POPULATIONS = ('unique-query', 'all-rows')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_spec_bindings(plan):
    for name, path in plan['spec_files'].items():
        if sha256(path) != plan[f'{name}_spec_sha256']:
            raise ValueError(f'Frozen target protocol changed: {name}')


def validate_support_population(support, heldout, rows, cards):
    if (len(support['indices']) != 100 or len(support['query_ids']) != 100
            or len(support['query_hashes']) != 100):
        raise ValueError('K100 support must contain 100 rows with complete identity')
    for index, query_id, query_hash, truth in zip(
            support['indices'], support['query_ids'], support['query_hashes'],
            support['true_cardinality']):
        if (rows[index]['id'] != query_id or rows[index]['query_hash'] != query_hash
                or float(cards[index][0]) != truth):
            raise ValueError('K100 support identity mismatch')
    if len(set(support['query_hashes'])) != 100:
        raise ValueError('K100 support hashes must be unique')
    if set(support['query_hashes']) & set(heldout['query_hashes']):
        raise ValueError('K100 support hashes overlap held-out population')


def environment():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Target evaluation is CPU-only')
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(BASE / 'two-stage-readout-cpu-recovery-20261204/scripts'))
    sys.path.insert(0, str(BASE / 'readout-head-k100-20261208/scripts'))
    import adaptation100
    import contract
    import model_adapter
    contract.original()
    return torch, contract, model_adapter, adaptation100


def predictions(torch, model, store, indices):
    output = {}
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            subset = indices[start:start + 128]
            batch = store.batch(subset, 'cpu')
            output.update(zip(subset, map(float, model(batch).reshape(-1))))
    return output


def metrics(truth, prediction):
    import math
    import statistics
    errors = [abs(max(prediction[i], 0.) - math.log(max(truth[i], 1.)))
              for i in range(len(truth))]
    def quantile(values):
        ordered = sorted(values)
        rank = (len(ordered) - 1) * .95
        low = int(rank)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
    return {'n': len(truth), 'log_q95': quantile(errors),
            'q95': quantile([math.exp(value) for value in errors]),
            'log_mae': statistics.mean(errors)}


def source_selection(selection):
    arms = {name: selection['selected_by_arm'][name.replace('-', '_')]['checkpoint']
            for name in ('SO-lambda0', 'SO-lambda1', 'ERM-lambda0', 'ERM-lambda1')}
    arms['ERM-control'] = selection['selected_erm']['file'].replace('.npz', '.pt')
    return arms


def run():
    torch, contract, model_adapter, adaptation100 = environment()
    selection_path = ROOT / 'selection.json'
    selection = json.loads(selection_path.read_text())
    if selection['target_databases_read'] != []:
        raise ValueError('Source selection was not frozen before target access')
    k0 = json.loads((K0 / 'spec.json').read_text())
    k100 = json.loads((K100 / 'spec.json').read_text())
    spec_paths = {'k0': K0 / 'spec.json', 'k100': K100 / 'spec.json'}
    for name, spec in (('k0', k0), ('k100', k100)):
        if spec['selection_use'] != 'none':
            raise ValueError(f'{name} target protocol allows selection')
    capacity = contract.read(k0['ready']['capacity'])
    model_files = source_selection(selection)
    selected = {}
    for arm, name in model_files.items():
        selection_key = arm.replace('-', '_')
        chosen = (selection['selected_erm'] if arm == 'ERM-control'
                  else selection['selected_by_arm'][selection_key])
        path = ROOT / name
        if sha256(path) != chosen['checkpoint_sha256']:
            raise ValueError(f'Selected model hash mismatch: {name}')
        selected[arm] = {'checkpoint': name, 'checkpoint_sha256': chosen['checkpoint_sha256'],
                         'prediction': f'{arm}-target.csv'}
    populations = {}
    for database in DATABASES:
        populations[database] = {
            'K0': dict(k0['evaluation_plan']['databases'][database]['populations'])}
        if database in K100_DATABASES:
            populations[database]['K100'] = dict(k100['population'][database])
    target_plan = {'protocol': 'k0-balanced-target-v1',
                   'selection_sha256': sha256(selection_path), 'selected': selected,
                   'populations': populations, 'runtime_metrics': {},
                   'spec_files': {name: str(path) for name, path in spec_paths.items()},
                   'k0_spec_sha256': sha256(K0 / 'spec.json'),
                   'k100_spec_sha256': sha256(K100 / 'spec.json')}
    plan_path = ROOT / 'target_plan.json'
    if plan_path.exists():
        raise FileExistsError('target_plan.json exists, refusing to overwrite target evidence')
    if any((ROOT / item['prediction']).exists() for item in selected.values()):
        raise FileExistsError('Target prediction output already exists, refusing overwrite')
    runtime_metrics = {}
    for arm in ARMS:
        checkpoint = ROOT / selected[arm]['checkpoint']
        state = torch.load(checkpoint, weights_only=False, map_location='cpu')
        runtime_metrics[arm] = {}
        mapping_spec = json.loads((K0 / 'spec.json').read_text())
        mapping_module = importlib.import_module(contract.original()[0] + '.official_mappings')
        store_pool = mapping_module.OfficialStorePool(mapping_spec['data']['cache_root'],
                                                       mapping_spec['mapping_root'], max_open=1,
                                                       mapping_mode='mapping')
        output = ROOT / selected[arm]['prediction']
        with output.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['arm', 'database', 'endpoint', 'population', 'query_id', 'query_hash',
                             'true_cardinality', 'log_prediction'])
            for database in DATABASES:
                store = store_pool.get('test', database)
                runtime_metrics[arm][database] = {}
                for endpoint in populations[database]:
                    endpoint_plan = populations[database][endpoint]
                    model = model_adapter.build_model(contract.model_config(contract.ARMS[0], capacity))
                    model.load_state_dict(state['weights'], strict=True)
                    model.eval()
                    adaptation_audit = None
                    if endpoint == 'K100':
                        support = endpoint_plan['support']
                        validate_support_population(support, endpoint_plan['all-rows'],
                                                    store.rows, store.cards)
                        support_batch = store.batch(support['indices'], 'cpu')
                        with torch.no_grad():
                            features = model._head_input(support_batch).detach()
                        adaptation_audit = adaptation100.adapt_head(
                            model, features, support_batch['pg_log'].detach(), support_batch['label'].detach())
                    all_indices = endpoint_plan['all-rows']['indices']
                    prediction = predictions(torch, model, store, all_indices)
                    runtime_metrics[arm][database][endpoint] = {
                        'adaptation': adaptation_audit, 'populations': {}}
                    for population in POPULATIONS:
                        indices = endpoint_plan[population]['indices']
                        truth = [float(store.cards[index, 0]) for index in indices]
                        values = [prediction[index] for index in indices]
                        runtime_metrics[arm][database][endpoint]['populations'][population] = metrics(truth, values)
                        for index, true_value, predicted in zip(indices, truth, values):
                            row = store.rows[index]
                            writer.writerow([arm, database, endpoint, population, row['id'], row['query_hash'],
                                             format(true_value, '.17g'), format(predicted, '.17g')])
                    del model
        selected[arm]['prediction_sha256'] = sha256(output)
        del store_pool
    target_plan['selected'] = selected
    target_plan['runtime_metrics'] = runtime_metrics
    target_plan['selection_sha256'] = sha256(selection_path)
    validate_spec_bindings(target_plan)
    plan_path.write_text(json.dumps(target_plan, indent=2, allow_nan=False))
    print(json.dumps({'arms': len(ARMS), 'databases': list(DATABASES),
                      'selection_sha256': target_plan['selection_sha256']}))


if __name__ == '__main__':
    run()
