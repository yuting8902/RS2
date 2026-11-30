"""Validated, reproducible configuration; no dependency on SubspaceAD_ code."""
import copy
import hashlib
import json
from pathlib import Path
import yaml

MODES = ('random_only', 'coverage_only', 'residual_only', 'random_residual',
         'coverage_residual', 'random_gate', 'coverage_gate', 'two_stage')
METRICS = ('mean', 'p90', 'high_error_ratio')


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def load_configs(paths_file, selection_file):
    with Path(paths_file).open(encoding='utf-8') as f:
        paths = yaml.safe_load(f) or {}
    with Path(selection_file).open(encoding='utf-8') as f:
        selection = yaml.safe_load(f) or {}
    c = _merge(copy.deepcopy(paths), selection)
    validate(c)
    return c


def validate(c):
    if c['feature']['variant'] != 'a1_adapted_final' or int(c['feature']['image_size']) != 672:
        raise ValueError('Only the A1 adapted-final / 672px feature configuration is validated')
    if c['selection']['mode'] not in MODES:
        raise ValueError('Invalid selection.mode; choose from '+str(MODES))
    for key in ('gate_metric',):
        if c['stage2'][key] not in METRICS:
            raise ValueError(f'Invalid stage2.{key}')
    if c.get('residual_gate', {}).get('metric', 'mean') not in METRICS:
        raise ValueError('Invalid residual_gate.metric')
    if c['pca']['mode'] not in ('fixed', 'explained_variance'):
        raise ValueError('pca.mode must be fixed or explained_variance')
    if c['pca']['mode'] == 'fixed' and int(c['pca']['fixed_dim']) < 1:
        raise ValueError('fixed_dim must be positive')
    if not 0 < float(c['pca']['explained_variance']) <= 1:
        raise ValueError('explained_variance must be in (0, 1]')
    if c['pca'].get('whiten', False) or int(c['pca'].get('drop_k', 0)):
        raise NotImplementedError('Current PCA parity supports whiten=false and drop_k=0')
    if c['stage1']['score'] not in ('mean', 'topk', 'tail_aware'):
        raise ValueError('stage1.score: mean | topk | tail_aware')
    if not 0 < float(c['stage1'].get('topk_fraction', 0.1)) <= 1:
        raise ValueError('stage1.topk_fraction must be in (0,1]')
    if float(c['stage1'].get('tail_gamma', 1)) < 0:
        raise ValueError('stage1.tail_gamma must be >= 0')
    if c['stage1']['compute_dtype'] not in ('float16', 'float32'):
        raise ValueError('stage1.compute_dtype: float16 or float32')
    if c['stage1']['cache_mode'] not in ('precompute', 'stream', 'auto'):
        raise ValueError('stage1.cache_mode: precompute | stream | auto')
    if int(c['stage1']['reference_chunk_size']) < 1 or int(c['stage1']['candidate_chunk_size']) < 1:
        raise ValueError('Coverage chunk sizes must be positive')
    if c['bootstrap']['method'] not in ('random', 'coverage'):
        raise ValueError('bootstrap.method: random | coverage')
    if c['bootstrap']['enabled'] not in ('auto', False):
        raise ValueError('bootstrap.enabled: auto | false')
    if int(c['selection']['max_new_images_per_class']) < 0:
        raise ValueError('max_new_images_per_class must be nonnegative')
    aug = c['augmentation']
    if aug.get('cache_policy', 'accepted_only') not in ('accepted_only','persistent'):
        raise ValueError('augmentation.cache_policy must be accepted_only or persistent')
    if aug.get('enabled', False):
        if aug['method'] != 'rotate' or not 1 <= int(aug['count']) <= 300:
            raise ValueError('Augmentation supports only rotate with 1..300 repeats')
    res = c.get('residual_gate', {})
    if res.get('threshold_policy', 'initial_quantile') not in ('initial_quantile', 'dynamic_quantile'):
        raise ValueError('Invalid residual_gate.threshold_policy')
    for qname in ('acceptance_quantile', 'high_error_patch_quantile'):
        if not 0 < float(res.get(qname, .75)) < 1:
            raise ValueError(f'residual_gate.{qname} must be strictly between 0 and 1')
    if int(res.get('min_calibration_candidates', 2)) < 1:
        raise ValueError('residual_gate.min_calibration_candidates >= 1 required')
    cp = c.get('checkpoints', {'mode': 'auto'})
    if cp.get('mode', 'auto') not in ('auto', 'interval', 'explicit'):
        raise ValueError('checkpoints.mode must be auto|interval|explicit')
    if int(cp.get('interval', 1)) < 1 or int(cp.get('target_intervals', 4)) < 1:
        raise ValueError('checkpoints.interval/target_intervals must be >=1')
    if cp.get('mode') == 'explicit':
        values = cp.get('values', [])
        if not isinstance(values, list) or any(not isinstance(v,int) or v<0 for v in values):
            raise ValueError('checkpoints.values must be nonnegative integer list')


def fingerprint(c):
    canonical = copy.deepcopy(c)
    canonical.pop('output', None)
    # Evaluation/report parameters do not influence chosen images, but retaining all
    # of them is safer for interrupted/resumed experiments.
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, default=str).encode()).hexdigest()
