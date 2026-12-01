"""Synthetic seven-class tests: no DINO checkpoint, CUDA or SubspaceAD required."""
import csv
import json
from pathlib import Path
import pytest
from rs_tools.combine import prepare
from rs_tools.common import read_csv

CLASSES=[f'class{i}' for i in range(1,8)]


def _fixtures(tmp_path):
    root=tmp_path/'v2_exp';root.mkdir()
    (root/'experiment_spec.json').write_text(json.dumps({'classes':CLASSES}))
    rows=[]
    for mode,run in [('random_only','random_seed42_abcd'),('coverage_gate','coverage_seed42_efgh')]:
        for cls in CLASSES:
            for k in (0,2,4):
                source=root/'selection_runs'/run/'training_snapshots'/cls/f'K{k:03d}'
                dest=source/cls/'train'/'good';dest.mkdir(parents=True)
                (dest/'init.jpg').write_bytes(b'base: '+cls.encode())
                for index in range(k):
                    (dest/f'{index:03d}.jpg').write_bytes(f'{mode}:{cls}:{index}'.encode())
                status='reached' if not(mode=='coverage_gate' and cls=='class7' and k==4) else 'unreached'
                rows.append({'run_id':run,'mode':mode,'seed':42,'class_name':cls,
                             'k':k,'status':status,'training_root':str(source) if status=='reached' else ''})
    with (root/'checkpoint_manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return root


def test_combined_seven_classes_and_incomplete_k(tmp_path):
    root=_fixtures(tmp_path)
    jobs=prepare(root,method='symlink',execute=True)
    assert len(jobs)==6
    ready=[x for x in jobs if x['status']!='incomplete']
    assert len(ready)==5
    assert len([x for x in jobs if x['baseline_reuse_of']])==1
    sample=next(r for r in jobs if r['mode']=='random_only' and int(r['k'])==4)
    path=Path(sample['training_root'])
    assert {p.name for p in path.iterdir() if p.is_dir()}==set(CLASSES)
    for c in CLASSES:
        assert len(list((path/c/'train'/'good').glob('*.jpg')))==5
    failure=next(r for r in jobs if r['mode']=='coverage_gate' and int(r['k'])==4)
    assert failure['status']=='incomplete'
    assert 'class7' in failure['missing_classes']
    assert not (root/'combined_training_sets'/failure['run_id']/'K004').exists()
    assert len(read_csv(root/'combined_jobs.csv'))==6
    # Must be idempotent; never regenerate selection and do not lose results.
    again=prepare(root,method='symlink',execute=True)
    assert len(again)==6


def test_combined_refuses_stale_sources(tmp_path):
    root=_fixtures(tmp_path)
    jobs=prepare(root,execute=True)
    row=next(r for r in jobs if r['mode']=='random_only' and int(r['k'])==2)
    # Modify one source image to test that a previously generated combined root
    # is not silently reused for a different selection result.
    source=root/'selection_runs'/row['run_id']/'training_snapshots'/'class1'/'K002'/'class1'/'train'/'good'/'000.jpg'
    source.write_bytes(b'changed_source_image')
    with pytest.raises(ValueError,match='no longer matches'):
        prepare(root,execute=True)


def test_baseline_not_shared_when_training_images_differ(tmp_path):
    root=_fixtures(tmp_path)
    target=root/'selection_runs'/'coverage_seed42_efgh'/'training_snapshots'/'class1'/'K000'/'class1'/'train'/'good'/'init.jpg'
    target.write_bytes(b'alternative class1 base')
    jobs=prepare(root,execute=True)
    assert not any(row['baseline_reuse_of'] for row in jobs)


def test_actual_seven_class_selection_runner_exports_combined(monkeypatch,tmp_path):
    """Exercise the real RS experiment runner on 7 classes using fake DINO outputs."""
    import hashlib
    import numpy as np
    import yaml
    from PIL import Image
    from repselect.runner import experiment_runner as module
    from repselect.utils.config import load_configs
    from rs_tools.common import read_csv

    def image(p,num):
        p.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(np.random.default_rng(num).integers(0,255,(8,8,3),dtype=np.uint8)).save(p)
    for n,cls in enumerate(CLASSES):
        for i in range(2):image(tmp_path/'A'/cls/'train'/'good'/f'{i}.png',100*n+i+1)
        for i in range(3):image(tmp_path/'U'/cls/f'{i}.png',100*n+i+25)
        image(tmp_path/'R'/cls/'good'/'r.png',100*n+51)
        image(tmp_path/'V'/cls/'val'/'good'/'v.png',100*n+71)
    project=Path(__file__).resolve().parents[1]
    config=load_configs(project/'configs/paths.yaml',project/'configs/selection.yaml')
    config['data'].update(initial_train_root=str(tmp_path/'A'),candidate_root=str(tmp_path/'U'),
        reference_good_root=str(tmp_path/'R'),validation_good_root=str(tmp_path/'V'),
        assume_candidates_verified_good=True)
    config['output'].update(root=str(tmp_path/'outputs'),cache_root=str(tmp_path/'cache'))
    config['pca'].update(fixed_dim=2,eigen_device='cpu')
    config['bootstrap']['min_images']=2
    config['selection']['max_new_images_per_class']=2
    config['stage1'].update(compute_device='cpu',compute_dtype='float32',
        reference_chunk_size=8,candidate_chunk_size=6,cache_mode='precompute')
    config['checkpoints']['target_intervals']=2
    class FakeFeatures:
        def __init__(self,c):self.root=Path(c['output']['cache_root'])
        def get(self,r):
            n=int(hashlib.sha256(r.id.encode()).hexdigest()[:8],16)
            return np.random.default_rng(n).normal(size=(12,6)).astype(np.float32)
        def warm(self,records):pass
    monkeypatch.setattr(module,'FeatureCache',FakeFeatures)
    paths,selection,experiments=[tmp_path/x for x in ('paths.yaml','selection.yaml','experiments.yaml')]
    paths.write_text(yaml.safe_dump({key:config[key] for key in ('model','data','output')}))
    selection.write_text(yaml.safe_dump({key:value for key,value in config.items()
                           if key not in ('model','data','output')}))
    experiments.write_text(yaml.safe_dump({'experiment_name':'all_seven','seeds':[42],
        'modes':['random_only','coverage_only'],'combined_training_sets':
        {'enabled':True,'method':'symlink'}}))
    root=module.run_experiments(paths,selection,experiments)
    jobs=read_csv(root/'combined_jobs.csv')
    assert len(jobs)==6  # 2 methods x K00/K01/K02, one shared K00
    assert sum(bool(x['baseline_reuse_of']) for x in jobs)==1
    assert all(r['status']!='incomplete' for r in jobs)
    for r in jobs:
        train=Path(r['training_root'])
        assert {p.name for p in train.iterdir() if p.is_dir()}==set(CLASSES)
        for cls in CLASSES:
            assert len(list((train/cls/'train'/'good').glob('*.png')))==2+int(r['k'])


def test_experiment_refuses_to_mix_different_class_sets(tmp_path):
    import yaml
    from repselect.runner.experiment_runner import run_experiments
    from repselect.utils.config import load_configs
    project=Path(__file__).resolve().parents[1]
    cfg=load_configs(project/'configs/paths.yaml',project/'configs/selection.yaml')
    cfg['output']['root']=str(tmp_path/'out')
    (tmp_path/'out'/'clash').mkdir(parents=True)
    (tmp_path/'out'/'clash'/'experiment_spec.json').write_text(json.dumps({'classes':['class1']}))
    paths,selection,experiments=[tmp_path/x for x in ('paths.yaml','selection.yaml','experiments.yaml')]
    paths.write_text(yaml.safe_dump({key:cfg[key] for key in ('model','data','output')}))
    selection.write_text(yaml.safe_dump({key:value for key,value in cfg.items()
                           if key not in ('model','data','output')}))
    experiments.write_text(yaml.safe_dump({'experiment_name':'clash','modes':['random_only']}))
    with pytest.raises(ValueError,match='DIFFERENT class set'):
        run_experiments(paths,selection,experiments,classes=CLASSES)
