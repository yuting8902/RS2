"""One full sequential run yields zero and intermediate K snapshots.
K counts accepted new images including bootstrap, NEVER rejected attempts.
"""
from pathlib import Path
from ..utils.io import link_or_copy, atomic_json, save_rows


def checkpoint_values(budget, config):
    budget = int(budget)
    mode = config.get('mode','auto')
    if budget < 0:
        raise ValueError('Budget must be nonnegative')
    if mode == 'auto':
        intervals = max(1, int(config.get('target_intervals', 4)))
        result = [int((i*budget/intervals) + .5) for i in range(intervals+1)]
    elif mode == 'interval':
        step = int(config['interval'])
        result = list(range(0, budget+1, step))
    elif mode == 'explicit':
        result = [int(k) for k in config['values'] if 0 <= int(k) <= budget]
    else:
        raise ValueError(f'Unknown checkpoint.mode: {mode}')
    return sorted(set([0, budget] + result))


def accepted_prefix(state):
    # Bootstrap is consumed before stage-1 proposals; later sequential accepts follow.
    return list(state.get('bootstrap', [])) + list(state.get('accepted', []))


def export_class_snapshots(c, cls, groups, state, root, *, available_only=True):
    """Export append-only snapshot folders and a manifest for each reachable requested K.
    Does not create impossible K when Gate refuses to select enough candidates.
    """
    root = Path(root)
    lookup = {r.id: r for arr in groups.values() for r in arr}
    ordered = accepted_prefix(state)
    max_budget = int(c['selection']['max_new_images_per_class'])
    vals = checkpoint_values(max_budget, c.get('checkpoints', {'mode':'auto'}))
    if c.get('checkpoints', {}).get('export_final_actual',True):
        vals = sorted(set(vals + [len(ordered)]))
    rows = []
    for k in vals:
        reached = k <= len(ordered)
        if k == 0 and len(groups['initial']) == 0:
            reached = False  # no empty-training K00 downstream PCA can be fit
        row = {'class_name':cls, 'k':k, 'requested_max_k':max_budget,
               'achieved_new':len(ordered), 'status':'reached' if reached else ('no_initial_images' if k==0 and not groups['initial'] else 'unreached'),
               'training_root': '', 'new_image_ids': '', 'total_training': ''}
        if not reached:
            rows.append(row)
            continue
        chosen = ordered[:k]
        out_dir = root / f'K{k:03d}'
        image_dir = out_dir / cls / 'train' / 'good'
        mode = c['output'].get('image_export','copy')
        for rec in groups['initial']:
            link_or_copy(rec.path, image_dir / Path(rec.path).name, mode)
        for image_id in chosen:
            rec = lookup[image_id]
            link_or_copy(rec.path, image_dir / f'{rec.digest[:10]}__{Path(rec.path).name}', mode)
        atomic_json(out_dir/'snapshot.json', {'class_name': cls, 'k': k,
            'initial_ids': [r.id for r in groups['initial']],
            'new_ids': chosen, 'training_root': str(out_dir.resolve())})
        row.update(training_root=str(out_dir.resolve()), new_image_ids=';'.join(chosen),
                   total_training=len(groups['initial'])+k)
        rows.append(row)
    save_rows(root/'checkpoints.csv', rows)
    return rows
