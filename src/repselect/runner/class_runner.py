"""Per-class transactional sequential controller. No SubspaceAD_ runtime imports.

One persistent acceptance sequence, all K checkpoints derived from its prefixes.
"""
import hashlib
import json
import logging
import random
import time
from pathlib import Path

from ..data.datasets import GOOD_LABELS, build_class_records
from ..features.cache import FeatureCache
from ..features.augmentation import AugmentedFeatureCache
from ..pca.model import StatsRepository, fit_from_stats
from ..pca.residual import reference_metrics, image_error_metric, calibrate_ratio_threshold
from ..selection.coverage import CoverageEngine
from ..selection.gate import PCAImprovementGate
from ..selection.residual_gate import ResidualGate, candidate_patch_threshold
from ..evaluation.checkpoints import export_class_snapshots
from ..utils.config import fingerprint
from ..utils.io import atomic_json, link_or_copy, save_rows


def _data_hash(groups):
    rows = [(split, r.id, r.path, r.digest, r.label, r.source)
            for split, arr in groups.items() for r in arr]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def _new_state(c, groups):
    return {'config_hash': fingerprint(c), 'data_hash': _data_hash(groups),
            'bootstrap': [], 'accepted': [], 'attempted': [], 'decisions': [],
            'ratio_threshold': None, 'residual_initial_scores': None,
            'residual_gate_state': None, 'stop_reason': None,
            'runtime_seconds': 0.0, 'pca_trial_fit_count': 0}


def _export_class(c, cls, groups, state, out):
    output = Path(c['output']['root']) / c['experiment']['run_name']
    mode = c['output'].get('image_export', 'copy')
    lookup = {r.id: r for arr in groups.values() for r in arr}
    chosen = state['bootstrap'] + state['accepted']
    for image_id in chosen:
        r = lookup[image_id]
        sub = Path(cls) / 'train' / 'good' / f'{r.digest[:10]}__{Path(r.path).name}'
        link_or_copy(r.path, output / 'selected_only' / sub, mode)
        link_or_copy(r.path, output / 'merged_training_set' / sub, mode)
    for r in groups['initial']:
        link_or_copy(r.path, output / 'merged_training_set' / cls / 'train' / 'good' / Path(r.path).name, mode)
    save_rows(out / 'selection_decisions.csv', state['decisions'])
    save_rows(out / 'selected_ids.csv', [
        {'image_id': i, 'order': j+1,
         'phase': 'bootstrap' if i in state['bootstrap'] else 'gate'}
        for j,i in enumerate(chosen)])
    atomic_json(out / 'summary.json', {
        'class_name': cls, 'mode': c['selection']['mode'],
        'initial_count': len(groups['initial']), 'candidate_count': len(groups['candidate']),
        'reference_count': len(groups.get('reference',[])),
        'validation_count': len(groups.get('validation',[])),
        'bootstrap_count': len(state['bootstrap']), 'accepted_count': len(state['accepted']),
        'total_new': len(chosen), 'attempted': len(state['attempted']),
        'stop_reason': state['stop_reason'], 'final_pca_dim': state.get('final_pca_dim'),
        'runtime_seconds': state.get('runtime_seconds'),
        'pca_trial_fit_count': state.get('pca_trial_fit_count',0),
        'ratio_threshold': state.get('ratio_threshold'),
        'residual_gate_state': state.get('residual_gate_state'),
    })
    if c.get('checkpoints', {}).get('export_training_snapshots', True):
        export_class_snapshots(c, cls, groups, state,
                               output / 'training_snapshots' / cls)


def run_class(c, cls, features=None, groups=None):
    start_time = time.monotonic()
    groups = groups if groups is not None else build_class_records(c, cls)
    groups['candidate'] = [r for r in groups['candidate'] if r.label != 'confirmed_abnormal']
    features = features if features is not None else FeatureCache(c)
    out = Path(c['output']['root']) / c['experiment']['run_name'] / 'logs' / cls
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / 'controller_state.json'
    if checkpoint.exists() and not c['selection'].get('resume', True):
        raise FileExistsError(f'{cls}: existing checkpoint at {checkpoint}. Change experiment.run_name '
                              'or enable Resume; this protects previous outputs.')
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding='utf-8'))
        if state.get('config_hash') != fingerprint(c) or state.get('data_hash') != _data_hash(groups):
            raise ValueError('Resume config/data mismatch; change experiment.run_name or remove old checkpoint.')
        logging.info('Resuming %s: bootstrap=%d accepted=%d tried=%d', cls,
                     len(state['bootstrap']), len(state['accepted']), len(state['attempted']))
    else:
        state = _new_state(c, groups)
    if state.get('stop_reason') is not None and state.get('final_pca_dim') is not None:
        logging.info('%s completed; exporting existing results without feature extraction', cls)
        _export_class(c, cls, groups, state, out)
        return state

    lookup = {r.id:r for arr in groups.values() for r in arr}
    candidates = {r.id:r for r in groups['candidate']}
    initial = [r.id for r in groups['initial']]
    chosen = list(state['bootstrap']) + list(state['accepted'])
    eligible = set(candidates) - set(state['bootstrap']) - set(state['attempted'])
    budget = int(c['selection']['max_new_images_per_class'])
    mode = 'coverage_gate' if c['selection']['mode'] == 'two_stage' else c['selection']['mode']
    needs_cov = mode in ('coverage_only','coverage_residual','coverage_gate') or c['bootstrap']['method'] == 'coverage'
    needs_pca_gate = mode in ('random_gate','coverage_gate')
    needs_res_gate = mode in ('random_residual','coverage_residual')
    base_runtime = float(state.get('runtime_seconds', 0))

    b_min = int(c['bootstrap']['min_images']) if c['bootstrap']['enabled'] == 'auto' else 0
    needed = max(0, b_min-len(initial)-len(state['bootstrap']))
    if needed > budget-len(chosen):
        raise ValueError(f'{cls}: bootstrap requires {needed} additions but only {budget-len(chosen)} slots remain')
    if needed > sum(candidates[i].label in GOOD_LABELS for i in eligible):
        raise ValueError(f'{cls}: bootstrap_insufficient_verified_good; use verified labels or manifest')
    if not initial and not chosen and needed == 0:
        raise ValueError(f'{cls}: no initial normal images and bootstrap is disabled')
    if needs_pca_gate and len(groups.get('reference',[])) < int(c['stage2'].get('min_reference_images',1)):
        raise ValueError(f'{cls}: independent R_good required by PCA Improvement Gate')
    if needs_cov or mode == 'residual_only' or needs_res_gate:
        features.warm(groups['candidate'])

    stats_features = (AugmentedFeatureCache(features, c) if c['augmentation'].get('enabled')
                      else features)
    repo = StatsRepository(stats_features, lookup, augmentation=c['augmentation'])
    coverage = None
    if needs_cov:
        coverage = CoverageEngine(c, groups['candidate'], features, cls, initial)
        coverage.initialize_coverage([lookup[i] for i in initial + chosen])

    # Bootstrap is transactional, and counts toward max_new_images.
    for _ in range(needed):
        trusted = sorted(i for i in eligible if candidates[i].label in GOOD_LABELS)
        if not trusted:
            raise ValueError('bootstrap_insufficient_verified_good')
        if c['bootstrap']['method'] == 'coverage':
            candidate = coverage.propose(trusted)
            if candidate is None:
                raise ValueError('Coverage bootstrap has no eligible candidate')
            image_id = candidate['image_id']
        else:
            image_id = random.Random(int(c['experiment']['seed']) + 100000*(len(state['bootstrap'])+1)).choice(trusted)
        state['bootstrap'].append(image_id)
        state['decisions'].append({'image_id': image_id, 'phase':'bootstrap', 'status':'accept',
            'reason':c['bootstrap']['method']+'_bootstrap', 'accepted_k':len(state['bootstrap']),
            'cumulative_runtime_seconds':base_runtime+time.monotonic()-start_time})
        eligible.remove(image_id)
        chosen.append(image_id)
        if coverage:
            coverage.accept(image_id)
        state['runtime_seconds'] = base_runtime + time.monotonic()-start_time
        atomic_json(checkpoint, state)

    if not initial and not chosen:
        raise ValueError(f'{cls}: cannot build PCA from empty initial and bootstrap')
    stats = repo.combine(initial+chosen)
    model = fit_from_stats(stats, c['pca'])
    logging.info('%s: initial PCA dim=%d, PCA training patches=%d', cls, model.retained, stats.n)
    gate, baseline = None, None
    if needs_pca_gate:
        if c['stage2']['gate_metric'] == 'high_error_ratio' and state['ratio_threshold'] is None:
            fixed = c['stage2'].get('ratio_threshold')
            state['ratio_threshold'] = (float(fixed) if fixed is not None else
                calibrate_ratio_threshold(model, groups['reference'], features,
                                          float(c['stage2']['ratio_quantile'])))
        gate = PCAImprovementGate(c, features, repo, groups['reference'], state['ratio_threshold'])
        baseline = reference_metrics(model, groups['reference'], features,
                         c['stage2']['gate_metric'], state['ratio_threshold'])

    res_gate = None
    if needs_res_gate:
        res_gate = ResidualGate(c, features, groups['candidate'], model,
                                saved=state.get('residual_gate_state'), eligible_ids=eligible)
        state['residual_gate_state'] = res_gate.state()
        atomic_json(checkpoint, state)

    if mode == 'residual_only' and state['residual_initial_scores'] is None:
        metric = c['stage2']['gate_metric']  # v1-compatible config for A3
        if metric == 'high_error_ratio' and state['ratio_threshold'] is None:
            fixed = c['stage2'].get('ratio_threshold')
            trusted = [candidates[i] for i in sorted(eligible) if candidates[i].label in GOOD_LABELS]
            state['ratio_threshold'] = (float(fixed) if fixed is not None else
                candidate_patch_threshold(model, trusted, features,
                                          float(c['stage2']['ratio_quantile'])))
        state['residual_initial_scores'] = {
            i: image_error_metric(model.errors(features.get(candidates[i])),
                                  metric, state['ratio_threshold'])
            for i in sorted(candidates)}
        atomic_json(checkpoint, state)

    while len(chosen) < budget and eligible:
        iteration = len(state['attempted'])+1
        if mode in ('coverage_only','coverage_gate','coverage_residual'):
            proposal = coverage.propose(eligible)
            if proposal is None:
                state['stop_reason'] = 'gain_threshold_or_no_candidates'
                break
        elif mode == 'residual_only':
            scores = state['residual_initial_scores']
            image_id = sorted(eligible, key=lambda i:(-scores[i],i))[0]
            proposal = {'image_id':image_id, 'residual_score':scores[image_id]}
        else:
            image_id = random.Random(int(c['experiment']['seed'])+1000000+iteration).choice(sorted(eligible))
            proposal = {'image_id':image_id}

        image_id = proposal['image_id']
        record = candidates[image_id]
        eligible.remove(image_id)
        state['attempted'].append(image_id)
        trial = None
        if record.label not in GOOD_LABELS:
            result = {'status':'pending' if record.label=='unknown' else 'reject',
                      'reason':'label_unverified' if record.label=='unknown' else 'confirmed_abnormal'}
        elif gate:
            state['pca_trial_fit_count'] = state.get('pca_trial_fit_count',0)+1
            trial = gate.evaluate(record, model, stats, baseline)
            result = {'status':trial.status, 'reason':trial.reason,
                      'pca_delta':trial.delta, 'loss_before':trial.before,
                      'loss_after':trial.after, 'p95_before':trial.p95_before,
                      'p95_after':trial.p95_after}
        elif res_gate:
            decision = res_gate.evaluate(record, model)
            result = {'status':decision.status, 'reason':decision.reason,
                      'residual_score':decision.score, 'residual_acceptance_threshold':decision.threshold,
                      'residual_metric':res_gate.metric,
                      'high_error_patch_threshold':res_gate.patch_threshold}
            if decision.status == 'accept':
                try:
                    trial_stats = stats.plus(repo.get(image_id))
                    trial_model = fit_from_stats(trial_stats, c['pca'])
                except (ValueError,RuntimeError) as exc:
                    result.update(status='pending',reason=f'pca_update_failed:{str(exc)[:200]}')
        else:
            result = {'status':'accept', 'reason':'direct_accept_without_gate'}
        accepted_now = result['status'] == 'accept'
        if accepted_now:
            state['accepted'].append(image_id)
            chosen.append(image_id)
            if gate:
                stats, model = trial.trial_stats, trial.trial_model
                baseline = reference_metrics(model, groups['reference'], features,
                           c['stage2']['gate_metric'], state['ratio_threshold'])
            elif res_gate:
                stats, model = trial_stats, trial_model
                res_gate.on_accept(model, eligible)
            else:
                stats = stats.plus(repo.get(image_id))
                # Direct-accept methods fit a single PCA at selection end.
            if coverage:
                coverage.accept(image_id)
        if not accepted_now:
            # A rejected Trial PCA candidate is never used again by this run.
            # Drop its covariance statistics and optionally rotation features.
            repo.evict_rejected(image_id)
        if res_gate:
            state['residual_gate_state'] = res_gate.state()
        state['runtime_seconds'] = base_runtime + time.monotonic()-start_time
        state['decisions'].append({'iteration':iteration, 'phase':'proposal',
            'image_id':image_id, 'label':record.label, 'source':record.source,
            **proposal, **result, 'accepted_k':len(chosen),
            'cumulative_runtime_seconds':state['runtime_seconds']})
        atomic_json(checkpoint, state)
        logging.info('%s proposal=%d status=%s accepted=%d/%d', cls, iteration,
                     result['status'], len(chosen), budget)

    if state['stop_reason'] is None:
        state['stop_reason'] = 'max_budget' if len(chosen)>=budget else 'no_candidates'
    state['final_pca_dim'] = model.retained if gate or res_gate else fit_from_stats(stats,c['pca']).retained
    state['runtime_seconds'] = base_runtime + time.monotonic()-start_time
    atomic_json(checkpoint, state)
    _export_class(c, cls, groups, state, out)
    return state
