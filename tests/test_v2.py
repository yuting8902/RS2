"""v2 CPU tests require no H100, DINO weights, or SubspaceAD_ project."""
import copy
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from repselect.utils.config import load_configs, validate
from repselect.data.datasets import build_class_records
from repselect.evaluation.checkpoints import checkpoint_values
from repselect.selection.residual_gate import ResidualGate
from repselect.selection.coverage import CoverageEngine
from repselect.pca.model import StatsRepository, fit_from_stats
from repselect.runner.class_runner import run_class
from repselect.evaluation.downstream import import_results
from repselect.evaluation.reports import generate_reports


class FakeFeatures:
    def __init__(self, root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
    def get(self, rec):
        digest=int(hashlib.sha256(rec.id.encode()).hexdigest()[:8],16)
        return np.random.default_rng(digest).normal(size=(16,6)).astype(np.float32)
    def get_rotation(self, rec, index):
        arr=self.get(rec)
        rng=np.random.default_rng(index+101)
        return (arr + rng.normal(0,.1,arr.shape)).astype(np.float32)
    def warm(self, records):
        for r in records:self.get(r)


def save_img(path, seed):
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0,255,(8,8,3),dtype=np.uint8)).save(path)


def setup_case(tmp_path, *, n_candidates=5):
    for j in range(3):save_img(tmp_path/'A'/'c1'/'train'/'good'/f'{j}.png',j+1)
    for j in range(n_candidates):save_img(tmp_path/'U'/'c1'/f'{j}.png',j+30)
    for j in range(2):save_img(tmp_path/'R'/'c1'/'good'/f'{j}.png',j+60)
    for j in range(2):save_img(tmp_path/'V'/'c1'/'val'/'good'/f'{j}.png',j+90)
    root=Path(__file__).resolve().parents[1]
    c=load_configs(root/'configs'/'paths.yaml',root/'configs'/'selection.yaml')
    c['data'].update({'initial_train_root':str(tmp_path/'A'),
                      'candidate_root':str(tmp_path/'U'),
                      'reference_good_root':str(tmp_path/'R'),
                      'reference_subdir':'good',
                      'validation_good_root':str(tmp_path/'V'),
                      'assume_candidates_verified_good':True})
    c['output'].update({'root':str(tmp_path/'output'),
                        'cache_root':str(tmp_path/'cache'), 'image_export':'copy'})
    c['pca'].update({'fixed_dim':2,'eigen_device':'cpu'})
    c['stage1'].update({'compute_device':'cpu','compute_dtype':'float32',
                        'reference_chunk_size':16,'candidate_chunk_size':8,
                        'cache_mode':'precompute'})
    c['selection']['max_new_images_per_class']=3
    c['bootstrap']['min_images']=2
    return c


def test_k_nodes():
    assert checkpoint_values(8,{'mode':'auto','target_intervals':4})==[0,2,4,6,8]
    assert checkpoint_values(20,{'mode':'auto','target_intervals':4})==[0,5,10,15,20]
    assert checkpoint_values(10,{'mode':'auto','target_intervals':4})==[0,3,5,8,10]
    assert checkpoint_values(9,{'mode':'interval','interval':4})==[0,4,8,9]
    assert checkpoint_values(9,{'mode':'explicit','values':[0,1,3,8]})==[0,1,3,8,9]


def test_stage1_score_variants_consistent_single_patch(tmp_path):
    c=setup_case(tmp_path,n_candidates=3)
    fake=FakeFeatures(tmp_path/'F')
    groups=build_class_records(c,'c1')
    for method in ('mean','topk','tail_aware'):
        c['stage1']['score']=method
        cov=CoverageEngine(c,groups['candidate'],fake,'c1',[])
        cov.initialize_coverage(groups['initial'])
        values=[cov.score(rec.id) for rec in groups['candidate']]
        assert all(np.isfinite(row['gain']) for row in values)
        assert all(row['other_gain'] >= -1e-10 for row in values)
        assert all(0<=row['self_gain_ratio']<=1+1e-8 for row in values)
    # The gamma=0 weighting is mathematically mean coverage.
    c['stage1'].update(score='tail_aware',tail_gamma=0)
    cov=CoverageEngine(c,groups['candidate'],fake,'c1',[])
    cov.initialize_coverage(groups['initial'])
    v=cov.score(groups['candidate'][0].id)
    assert abs(v['gain']-v['common_mean_gain'])<1e-7


def test_seven_modes_and_snapshot_consistency(tmp_path):
    base=setup_case(tmp_path)
    fake=FakeFeatures(tmp_path/'F')
    modes=['random_only','coverage_only','residual_only','random_residual',
           'coverage_residual','random_gate','coverage_gate']
    for mode in modes:
        c=copy.deepcopy(base)
        c['selection']['mode']=mode
        c['experiment']['run_name']=mode
        c['stage2']['delta_min']=-100.0  # test only, ensures positive trial path
        c['residual_gate']['acceptance_quantile']=.40
        groups=build_class_records(c,'c1')
        state=run_class(c,'c1',features=fake,groups=groups)
        assert state['final_pca_dim']==2
        assert all(i not in state['bootstrap']+state['accepted'] for i in
                   [d['image_id'] for d in state['decisions'] if d['status'] in ('reject','pending')])
        cp=Path(c['output']['root'])/mode/'training_snapshots'/'c1'/'checkpoints.csv'
        assert cp.is_file()
        with cp.open(newline='') as f:rows=list(csv.DictReader(f))
        assert rows[0]['k']=='0'
        assert any(row['status']=='reached' for row in rows)
        for row in rows:
            if row['status']!='reached':continue
            k=int(row['k'])
            train=Path(row['training_root'])/'c1'/'train'/'good'
            assert len(list(train.glob('*.png')))==3+k
        if 'residual' in mode and mode!='residual_only':
            assert state['residual_gate_state']['acceptance_threshold'] is not None
            assert any('residual_score' in d for d in state['decisions'] if d.get('phase')=='proposal')


def test_no_rgood_for_residual_modes(tmp_path):
    c=setup_case(tmp_path)
    c['data']['reference_good_root']=None
    c['data']['validation_good_root']=None
    fake=FakeFeatures(tmp_path/'f')
    for mode in ('residual_only','random_residual','coverage_residual','random_only'):
        cc=copy.deepcopy(c)
        cc['selection']['mode']=mode
        cc['experiment']['run_name']=mode
        cc['stage2']['gate_metric']='high_error_ratio'
        cc['residual_gate']['metric']='high_error_ratio'
        state=run_class(cc,'c1',features=fake,groups=build_class_records(cc,'c1'))
        assert state['final_pca_dim'] == 2
        assert state['ratio_threshold'] is not None if mode=='residual_only' else True


def test_dynamic_residual_gate_uses_new_pca(tmp_path):
    c=setup_case(tmp_path)
    c['selection']['mode']='coverage_residual'
    c['residual_gate'].update(metric='p90',threshold_policy='dynamic_quantile',
                              acceptance_quantile=.1)
    state=run_class(c,'c1',features=FakeFeatures(tmp_path/'f'),
                    groups=build_class_records(c,'c1'))
    assert state['residual_gate_state'] is not None
    assert state['residual_gate_state']['threshold_policy']=='dynamic_quantile'


def test_augmented_stats_are_31x_patches(tmp_path):
    c=setup_case(tmp_path)
    groups=build_class_records(c,'c1')
    rec=groups['initial'][0]
    fake=FakeFeatures(tmp_path/'f')
    repo_plain=StatsRepository(fake,{rec.id:rec},augmentation={'enabled':False,'count':0})
    repo_aug=StatsRepository(fake,{rec.id:rec},augmentation={'enabled':True,'count':30})
    assert repo_aug.get(rec.id).n == 31*repo_plain.get(rec.id).n


def test_import_downstream_and_plot(tmp_path):
    root=tmp_path/'exp'
    root.mkdir()
    external=root/'subspacead'/'category_results.csv'
    external.parent.mkdir()
    external.write_text('category,TP,TN,FP,FN,Image_AUROC,pca_dim,threshold\n'
                        'c1,8,19,1,2,0.93,600,12.5\n',encoding='utf-8')
    rows=[{'job_id':'base','run_id':'runA','mode':'random_only','seed':42,
           'class_name':'c1','k':0,'training_root':'x','baseline_reuse_of':'',
           'results_csv':str(external)},
          {'job_id':'reuse','run_id':'runB','mode':'coverage_only','seed':42,
           'class_name':'c1','k':0,'training_root':'x','baseline_reuse_of':'base',
           'results_csv':''}]
    import pandas as pd
    pd.DataFrame(rows).to_csv(root/'downstream_jobs.csv',index=False)
    pd.DataFrame([{'run_id':'runA','mode':'random_only','class_name':'c1','k':0,
                   'mean_residual':2.,'p90_residual':3.,'high_error_ratio':.1}]).to_csv(
        root/'pca_evaluation.csv',index=False)
    imported=import_results(root)
    assert imported[0]['recall']==.8
    assert imported[0]['fpr']==.05
    assert imported[1]['result_status']=='imported'
    status=generate_reports(root)
    assert status['c1']['plots']>=1
    assert (root/'reports'/'c1'/'experiment_report.pdf').is_file()


def test_experiment_runner_end_to_end_synthetic(monkeypatch,tmp_path):
    """Seven modes + common PCA diagnostics + downstream job mapping, no DINO."""
    from repselect.runner import experiment_runner as module
    base=setup_case(tmp_path,n_candidates=5)
    base['selection']['max_new_images_per_class']=2
    base['stage2']['delta_min']=-100
    base['residual_gate']['acceptance_quantile']=.1
    base['checkpoints']={'mode':'auto','target_intervals':2,
                         'export_training_snapshots':True,'export_final_actual':True}
    import yaml
    paths=tmp_path/'paths.yaml'; config=tmp_path/'selection.yaml'; experiments=tmp_path/'experiments.yaml'
    from repselect.utils.config import _merge
    yaml.safe_dump({'model':base['model'],'data':base['data'],'output':base['output']},
                   paths.open('w'),sort_keys=False)
    yaml.safe_dump({k:v for k,v in base.items() if k not in ('model','data','output')},
                   config.open('w'),sort_keys=False)
    yaml.safe_dump({'experiment_name':'exp_smoke','seeds':[42],
                    'modes':['random_only','coverage_only','residual_only',
                             'random_residual','coverage_residual','random_gate','coverage_gate'],
                    'overrides':{},'mode_overrides':{}},experiments.open('w'))
    monkeypatch.setattr(module,'FeatureCache',lambda c:FakeFeatures(tmp_path/'fake'))
    exp=module.run_experiments(paths,config,experiments,classes=['c1'])
    import pandas as pd
    runs=pd.read_csv(exp/'selection_runs.csv')
    checkpoints=pd.read_csv(exp/'checkpoint_manifest.csv')
    jobs=pd.read_csv(exp/'downstream_jobs.csv')
    pca=pd.read_csv(exp/'pca_evaluation.csv')
    assert len(runs)==7
    assert set(runs['mode'])==set(['random_only','coverage_only','residual_only',
                                  'random_residual','coverage_residual','random_gate','coverage_gate'])
    assert len(checkpoints)>7
    assert len(jobs)>7
    assert len(pca)>0
    assert jobs['baseline_reuse_of'].notna().sum()==6
    status=generate_reports(exp)
    assert status['c1']['plots']>=1


def test_named_profiles_separate_metric_curves(tmp_path):
    from repselect.runner.experiment_runner import plan
    c=setup_case(tmp_path)
    cfg={'seeds':[42,43],'profiles':[
        {'name':'B2_mean','mode':'coverage_residual',
         'overrides':{'residual_gate':{'metric':'mean'}}},
        {'name':'B2_p90','mode':'coverage_residual',
         'overrides':{'residual_gate':{'metric':'p90'}}}]}
    specs=plan(c,cfg,['c1'])
    assert len(specs)==4
    assert len(set(run_id for run_id,*_ in specs))==4
    assert {label for _,_,_,label in specs}=={'B2_mean','B2_p90'}
    assert {item[1]['residual_gate']['metric'] for item in specs}=={'mean','p90'}


def test_exact_topk_aggregation_against_manual(tmp_path):
    c=setup_case(tmp_path,n_candidates=3)
    c['stage1'].update(score='topk',topk_fraction=.25)
    fake=FakeFeatures(tmp_path/'F')
    groups=build_class_records(c,'c1')
    engine=CoverageEngine(c,groups['candidate'],fake,'c1',[])
    engine.initialize_coverage(groups['initial'])
    rec=groups['candidate'][0]
    v=engine.vector(rec.id)
    gains=np.maximum(v-engine.base_coverage,0)
    manual=[]
    for j in range(len(engine.ids)):
        patch=gains[engine.offsets[j]:engine.offsets[j+1]]
        k=max(1,int(np.ceil(len(patch)*.25)))
        manual.append(np.sort(patch)[-k:].mean())
    assert engine.score(rec.id)['gain']==pytest.approx(float(np.mean(manual)),abs=1e-8)


def test_deterministic_torchvision_rotation(tmp_path):
    from repselect.features.augmentation import rotated_pil
    p=tmp_path/'test.png'
    save_img(p,11)
    import numpy as np
    a=np.asarray(rotated_pil(p,'demo-digest',0,42))
    b=np.asarray(rotated_pil(p,'demo-digest',0,42))
    assert np.array_equal(a,b)
