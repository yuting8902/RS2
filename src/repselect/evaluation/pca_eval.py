"""Optional COMMON validation-good PCA diagnostics, not a selection gate.
Scores are image-equal aggregates from original image features, no augmentation.
"""
import numpy as np
from ..pca.model import StatsRepository, fit_from_stats
from ..pca.residual import image_error_metric, calibrate_ratio_threshold
from ..features.augmentation import AugmentedFeatureCache


def evaluate_checkpoints(c, cls, groups, state, features, checkpoint_rows):
    if not c.get('pca_evaluation',{}).get('enabled',True) or not groups.get('validation'):
        return []
    records = {r.id:r for arr in groups.values() for r in arr}
    stats_features = AugmentedFeatureCache(features,c) if c['augmentation'].get('enabled') else features
    repo = StatsRepository(stats_features,records,augmentation=c['augmentation'])
    base_ids = [r.id for r in groups['initial']]
    chosen = state['bootstrap'] + state['accepted']
    ratio_threshold = c['pca_evaluation'].get('ratio_threshold')
    if ratio_threshold is None:
        # Fixed across K: calibrate on the ORIGINAL training set, not val/good.
        # If initial set is empty, initial Bootstrap defines the smallest valid baseline.
        calibration_ids = base_ids or chosen[:max(1,int(c['bootstrap']['min_images']))]
        if calibration_ids:
            pca0 = fit_from_stats(repo.combine(calibration_ids),c['pca'])
            calibration_records = [records[i] for i in calibration_ids]
            ratio_threshold = calibrate_ratio_threshold(pca0,calibration_records, features,
                     float(c['pca_evaluation'].get('ratio_quantile', .95)))
    result = []
    for cp in checkpoint_rows:
        if cp['status'] != 'reached':
            continue
        k = int(cp['k'])
        ids = base_ids + chosen[:k]
        if not ids:
            result.append({'class_name':cls, 'k':k,'status':'no_training_images'})
            continue
        try:
            pca = fit_from_stats(repo.combine(ids),c['pca'])
            vals = []
            p90s = []
            ratios = []
            for rec in groups['validation']:
                e = pca.errors(features.get(rec))
                vals.append(image_error_metric(e,'mean'))
                p90s.append(image_error_metric(e,'p90'))
                ratios.append(image_error_metric(e,'high_error_ratio',ratio_threshold))
            result.append({'class_name':cls,'k':k,'status':'ok',
                'pca_dim':pca.retained,'train_images':len(ids),
                'validation_images':len(groups['validation']),
                'mean_residual':float(np.mean(vals)), 'p90_residual':float(np.mean(p90s)),
                'high_error_ratio':float(np.mean(ratios)),
                'patch_threshold':float(ratio_threshold)})
        except (ValueError,RuntimeError) as exc:
            result.append({'class_name':cls,'k':k,'status':'failed:'+str(exc)[:200]})
    return result
