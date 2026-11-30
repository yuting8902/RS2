"""R_good-free sequential Residual Gate, with clearly separated thresholds.

Candidate image residual is a *proxy* for PCA gain, not measured improvement.
Calibration uses only verified candidate images, never R_good or val/good.
"""
from dataclasses import dataclass
import numpy as np
from ..pca.residual import image_error_metric
from ..data.datasets import GOOD_LABELS


@dataclass
class ResidualDecision:
    status: str
    reason: str
    score: float | None = None
    threshold: float | None = None


def candidate_patch_threshold(model, records, features, q):
    if not records:
        raise ValueError('No trusted candidate images for high_error_ratio calibration')
    blocks = [model.errors(features.get(r)) for r in records]
    return float(np.quantile(np.concatenate(blocks), float(q)))


def residual_scores(model, records, features, metric, patch_threshold=None):
    result = {}
    for r in records:
        e = model.errors(features.get(r))
        result[r.id] = image_error_metric(e, metric, patch_threshold)
    return result


class ResidualGate:
    def __init__(self, c, features, candidates, initial_pca, saved=None, eligible_ids=None):
        self.config = c['residual_gate']
        self.features = features
        self.records = {r.id: r for r in candidates}
        eligible_ids = set(eligible_ids) if eligible_ids is not None else set(self.records)
        self.metric = self.config['metric']
        self.saved = saved or {}
        self.patch_threshold = self.saved.get('patch_threshold')
        self.acceptance_threshold = self.saved.get('acceptance_threshold')
        self.n_calibration = int(self.saved.get('n_calibration', 0))
        if self.patch_threshold is None and self.metric == 'high_error_ratio':
            configured = self.config.get('high_error_patch_threshold')
            trusted = [self.records[i] for i in sorted(eligible_ids)
                       if self.records[i].label in GOOD_LABELS]
            self.patch_threshold = (float(configured) if configured is not None else
                candidate_patch_threshold(initial_pca, trusted, features,
                                          self.config['high_error_patch_quantile']))
        if self.acceptance_threshold is None:
            self.recalibrate(initial_pca, eligible_ids, strict=True)

    def recalibrate(self, pca, eligible_ids, strict=False):
        trusted = [self.records[i] for i in sorted(eligible_ids)
                   if i in self.records and self.records[i].label in GOOD_LABELS]
        n_min = int(self.config.get('min_calibration_candidates', 2))
        if len(trusted) < n_min:
            if strict:
                raise ValueError(f'Insufficient verified candidate images for Residual Gate calibration: '
                                 f'{len(trusted)} < {n_min}')
            # After consuming/rejecting most candidates, keep last calibrated cutoff.
            return False
        scores = residual_scores(pca, trusted, self.features, self.metric, self.patch_threshold)
        self.acceptance_threshold = float(np.quantile(list(scores.values()),
                             float(self.config['acceptance_quantile'])))
        self.n_calibration = len(scores)
        return True

    def evaluate(self, record, pca):
        if record.label not in GOOD_LABELS:
            return ResidualDecision('pending' if record.label == 'unknown' else 'reject',
                                    'label_unverified' if record.label == 'unknown' else 'confirmed_abnormal')
        score = image_error_metric(pca.errors(self.features.get(record)),
                                   self.metric, self.patch_threshold)
        accepted = score > self.acceptance_threshold
        return ResidualDecision('accept' if accepted else 'reject',
            'candidate_residual_above_threshold' if accepted else 'candidate_residual_below_threshold',
            float(score), float(self.acceptance_threshold))

    def on_accept(self, new_model, remaining_eligible):
        if self.config['threshold_policy'] == 'dynamic_quantile':
            self.recalibrate(new_model, remaining_eligible, strict=False)

    def state(self):
        return {'patch_threshold': self.patch_threshold,
                'acceptance_threshold': self.acceptance_threshold,
                'n_calibration': self.n_calibration,
                'metric': self.metric, 'threshold_policy': self.config['threshold_policy']}
