import copy
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch.nn.functional import smooth_l1_loss

LAMBDA_VALUES = (0.0, 1.0)
SEEDS = (42, 43, 44)
INITIALIZATIONS = ('SO', 'ERM')
STEPS = (2000, 3000, 4000)



def verify_manifest(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Frozen source mismatch: {name}')

def combined_objective(adapted_loss, before_loss, weight=0.):
    if weight < 0 or not math.isfinite(weight):
        raise ValueError('weight must be finite and nonnegative')
    return adapted_loss + weight * before_loss


def main(seed, initialization, weight, max_updates=None, erm_control=False):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert seed in SEEDS and initialization in INITIALIZATIONS
    assert weight in LAMBDA_VALUES
    assert not erm_control or (initialization == 'ERM' and weight == 0.)
    torch.set_num_threads(1)
    base = Path('/home/liushuaixi/weilin')
    root = base / 'k0-balanced-meta-20261216'
    p1 = base / 'p1-1000-20261215'
    p2 = base / 'p2-4000-20261215'
    verify_manifest(root)
    p2_inputs = json.loads((p2 / 'inputs.json').read_text())
    p2_input_sha = hashlib.sha256((p2 / 'inputs.json').read_bytes()).hexdigest()
    own_manifest = json.loads((root / 'manifest.json').read_text())
    if own_manifest['p2_inputs_sha256'] != p2_input_sha:
        raise ValueError('P2 task manifest hash receipt mismatch')
    for filename, expected_sha in p2_inputs['validation'].items():
        if hashlib.sha256((p1 / filename).read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f'Source validation input hash mismatch: {filename}')
    sys_path = base / 'meta-k100-gradient-20261213-004/scripts'
    import sys
    sys.path.insert(0, str(sys_path))
    import meta100_grad_evaluate as ev
    ev.frozen_modules()
    spec = json.loads((ev.ROOT / 'spec.json').read_text())
    entry = next(x for x in spec['checkpoints'] if x['group'] == 'initial'
                 and x['arm'] == ev.c.ARMS[0] and x['seed'] == seed)
    model, _ = ev.load_checkpoint(entry, ev.c.read(spec['capacity']), 'cpu')
    initial_path = p1 / f'{seed}{initialization}-1000.pt'
    initial_sha = hashlib.sha256(initial_path.read_bytes()).hexdigest()
    if p2_inputs['p1'][initial_path.name] != initial_sha:
        raise ValueError(f'Initial checkpoint hash mismatch: {initial_path}')
    initial = torch.load(initial_path, weights_only=False, map_location='cpu')
    if (initial['seed'], initial['mode'], initial['step']) != (seed, initialization, 1000):
        raise ValueError('Initial checkpoint identity mismatch')
    model.load_state_dict(initial['weights'], strict=True)
    model.eval()
    # The initialization determines weights only. Outer Adam is always fresh.
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    lambda_label = str(int(weight))
    arm = f'{seed}ERM-control' if erm_control else f'{seed}{initialization}-lambda{lambda_label}'
    if max_updates is None and any((root / f'{arm}-{step}.{suffix}').exists()
                                   for step in STEPS for suffix in ('pt', 'npz', 'json')):
        raise FileExistsError(f'Output already exists for {arm}, refusing overwrite')
    import time
    started = time.monotonic()
    logs = []
    clip_count = 0
    stop_at = 4000 if max_updates is None else min(4000, 1000 + max_updates)
    for local_step in range(1000, stop_at):
        episode_ids = [4 * local_step + offset for offset in range(4)]
        episodes = []
        for task_id in episode_ids:
            task_path = f'tasks/train{seed}-{task_id}.pt'
            expected_sha = p2_inputs['tasks'][task_path]
            actual_sha = hashlib.sha256((p2 / task_path).read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(f'Task hash mismatch: {task_path}')
            db, keys, support, query = torch.load(p2 / task_path, weights_only=False,
                                                   map_location='cpu')
            if db not in ev.c.TRAIN[:23] or len(keys) != 164:
                raise ValueError(f'Invalid task: {task_path}')
            episodes.append((support, query))
        optimizer.zero_grad(set_to_none=True)
        loss_records = []
        for support, query in episodes:
            if erm_control:
                support_loss = smooth_l1_loss(model(support), support['label'])
                query_loss = smooth_l1_loss(model(query), query['label'])
                objective = (100 * support_loss + 64 * query_loss) / 164
                loss_records.append({'erm': float(objective.detach())})
            else:
                features = model._head_input(support)
                fast_head, _ = ev.adapted_head(model, features, support, True)
                after = ev.query_objective(model, fast_head, query)
                before_prediction = model(query)
                before = smooth_l1_loss(before_prediction, query['label'])
                objective = combined_objective(after, before, weight)
                loss_records.append({'after': float(after.detach()), 'before': float(before.detach())})
            grads = torch.autograd.grad(objective, tuple(model.parameters()))
            for parameter, gradient in zip(model.parameters(), grads):
                parameter.grad = gradient.detach() / 4 if parameter.grad is None else parameter.grad + gradient.detach() / 4
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if float(norm) >= 1.:
            clip_count += 1
        if local_step == 1000 and initialization == 'SO' and weight == 0. and not erm_control:
            assert_lambda0_gradient_equivalence(model, episodes, ev)
        optimizer.step()
        if not torch.isfinite(norm) or any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError('Nonfinite training state')
        global_step = local_step + 1
        logs.append({'step': global_step, 'losses': loss_records, 'grad_norm': float(norm)})
        if global_step in STEPS and max_updates is None:
            checkpoint = {
                'weights': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'seed': seed, 'mode': 'ERM_CONTROL' if erm_control else 'SO_K0AUX', 'initialization': initialization,
                'initial_step': 1000, 'initial_sha256': initial_sha, 'lambda_before': weight,
                'global_step': global_step, 'optimizer_step': global_step - 1000,
                'optimizer_reset': True, 'clip': 1.,
            }
            path = root / f'{arm}-{global_step}.pt'
            temporary = path.with_suffix('.partial')
            torch.save(checkpoint, temporary)
            temporary.replace(path)
            metrics = {'global_step': global_step, 'wall_seconds_including_evaluation': __import__('time').monotonic() - started,
                       'clip_count_since_last_checkpoint': clip_count, 'init_mode': initialization,
                       'lambda_before': weight}
            (root / f'{arm}-{global_step}.json').write_text(json.dumps(metrics, allow_nan=False))
            # Save source K0 and fixed K100 development predictions using the P2 evaluator.
            # This uses only source validation databases and never target workloads.
            save_source_predictions(ev, model, p1, root / f'{arm}-{global_step}.npz')
            logs.clear()
            clip_count = 0
        if global_step % 100 == 0:
            with (root / f'{arm}.jsonl').open('a') as handle:
                handle.write(json.dumps(logs[-100:], allow_nan=False) + '\n')
            print(arm, global_step, round(__import__('time').monotonic() - started, 1),
                  round(float(norm), 6), flush=True)
    if max_updates is None:
        (root / f'{arm}.exit').write_text('0\n')
    else:
        (root / f'{arm}.smoke.json').write_text(json.dumps(
            {'updates': max_updates, 'seed': seed, 'initialization': initialization,
             'lambda_before': weight, 'optimizer_reset': True}, allow_nan=False))



def assert_lambda0_gradient_equivalence(model_template, episodes, ev):
    """Verify real zero-weight objective gradients equal direct adapted loss."""
    actual_model = copy.deepcopy(model_template)
    reference = copy.deepcopy(actual_model)
    actual_model.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)
    for support, query in episodes:
        features = actual_model._head_input(support)
        fast_head, _ = ev.adapted_head(actual_model, features, support, True)
        after = ev.query_objective(actual_model, fast_head, query)
        before = smooth_l1_loss(actual_model(query), query['label'])
        before_state = {key: value.detach().clone() for key, value in actual_model.state_dict().items()}
        before_head = actual_model(query)
        if any(not torch.equal(value, before_state[key])
               for key, value in actual_model.state_dict().items()):
            raise AssertionError('L_before forward mutated model state')
        if not torch.equal(before_head, actual_model(query)):
            raise AssertionError('L_before forward is not deterministic')
        actual_grads = torch.autograd.grad(combined_objective(after, before, 0.),
                                           tuple(actual_model.parameters()))
        for parameter, gradient in zip(actual_model.parameters(), actual_grads):
            parameter.grad = gradient.detach() / 4 if parameter.grad is None else parameter.grad + gradient.detach() / 4

        ref_features = reference._head_input(support)
        ref_head, _ = ev.adapted_head(reference, ref_features, support, True)
        direct_after = ev.query_objective(reference, ref_head, query)
        ref_grads = torch.autograd.grad(direct_after, tuple(reference.parameters()))
        for parameter, gradient in zip(reference.parameters(), ref_grads):
            parameter.grad = gradient.detach() / 4 if parameter.grad is None else parameter.grad + gradient.detach() / 4
        for actual, expected in zip(actual_grads, ref_grads):
            if not torch.allclose(actual, expected, rtol=1e-6, atol=1e-8):
                raise AssertionError('lambda=0 gradient differs from direct adapted loss')
    # Compare the exact gradient which the runner accumulates, after episode averaging.
    for actual, expected in zip(actual_model.parameters(), reference.parameters()):
        if actual.grad is None and expected.grad is None:
            continue
        if actual.grad is None or expected.grad is None or not torch.allclose(actual.grad, expected.grad, rtol=1e-6, atol=1e-8):
            raise AssertionError('lambda=0 gradient differs from direct adapted loss')

def save_source_predictions(ev, model, p1, output):
    import numpy as np
    arrays = {}
    for database in ('chembl', 'legalacts', 'telstra'):
        batches = torch.load(p1 / f'{database}.pt', weights_only=False, map_location='cpu')
        pg, labels = [torch.cat([batch[key] for batch in batches]) for key in ('pg_log', 'label')]
        with torch.no_grad():
            features = torch.cat([model._head_input(batch) for batch in batches])
            arrays[database + '_y'] = labels[500:].numpy()
            arrays[database + '_pre'] = (pg[500:] + model.head(features[500:]).flatten()).numpy()
        for draw in range(5):
            sl = slice(draw * 100, draw * 100 + 100)
            head = copy.deepcopy(model.head)
            opt = torch.optim.Adam(head.parameters(), lr=3e-4)
            for _ in range(100):
                prediction = pg[sl] + head(features[sl]).flatten()
                objective = smooth_l1_loss(prediction, labels[sl])
                opt.zero_grad()
                objective.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                adapted_main = pg[500:1524] + head(features[500:1524]).flatten()
                adapted_aux = pg[1524:] + head(features[1524:]).flatten()
            arrays[database + str(draw)] = torch.cat((adapted_main, adapted_aux)).numpy()
    np.savez_compressed(output, **arrays)


if __name__ == '__main__':
    import sys
    args = sys.argv[1:]
    if '--erm-control' in args:
        args.remove('--erm-control')
        main(int(args[0]), 'ERM', 0., None, True)
    else:
        limit = int(args[3]) if len(args) > 3 else None
        main(int(args[0]), args[1], float(args[2]), limit, False)
