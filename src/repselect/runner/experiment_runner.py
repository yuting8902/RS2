"""Independent experiment orchestrator: runs only RepresentativeSelection code.
Never calls SubspaceAD_.  Downstream jobs are a CSV contract for manual execution.
"""
import copy
import csv
import hashlib
import json
import logging
import random
from pathlib import Path
import numpy as np
import yaml

from ..data.datasets import discover_classes, build_class_records, load_label_manifest
from ..features.cache import FeatureCache
from ..utils.config import load_configs, validate, _merge
from ..runner.class_runner import run_class
from ..evaluation.pca_eval import evaluate_checkpoints
from ..utils.io import atomic_json, save_rows
from rs_tools.combine import prepare as prepare_combined_training_sets


def read_csv(path):
    with open(path,newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def plan(base, exp_cfg, classes=None):
    """Build explicit mode/seed or named-profile/seed comparisons.

    Named profiles let B2_mean, B2_p90 and B2_ratio appear as SEPARATE lines
    in downstream plots, rather than incorrectly pooling unlike treatments.
    """
    if 'profiles' in exp_cfg:
        profiles=exp_cfg['profiles']
    else:
        modes=exp_cfg.get('modes', ['random_only','coverage_only','residual_only',
            'random_residual','coverage_residual','random_gate','coverage_gate'])
        profiles=[{'name':mode,'mode':mode} for mode in modes]
    seeds=exp_cfg.get('seeds',[42])
    specs=[]
    seen=set()
    for profile in profiles:
        mode=profile['mode']
        label=profile.get('name',mode)
        if not label.replace('-','').replace('_','').isalnum():
            raise ValueError('Profile name must use letters/numbers/underscore/dash')
        for seed in seeds:
            c=copy.deepcopy(base)
            _merge(c,copy.deepcopy(exp_cfg.get('overrides',{})))
            _merge(c,copy.deepcopy(exp_cfg.get('mode_overrides',{}).get(mode,{})))
            _merge(c,copy.deepcopy(profile.get('overrides',{})))
            c['selection']['mode']=mode
            c['experiment']['seed']=int(seed)
            c['experiment']['profile_label']=label
            validate(c)
            token=hashlib.sha256(json.dumps({'label':label,'mode':mode,'seed':seed,
                'overrides':exp_cfg.get('overrides',{}),
                'mode_overrides':exp_cfg.get('mode_overrides',{}).get(mode,{}),
                'profile_overrides':profile.get('overrides',{})},
                sort_keys=True).encode()).hexdigest()[:8]
            run_id=f'{label}_seed{seed}_{token}'
            if run_id in seen:
                raise ValueError(f'Duplicate experiment profile run: {run_id}')
            seen.add(run_id)
            c['experiment']['run_name']=run_id
            specs.append((run_id,c,classes,label))
    if not specs:
        raise ValueError('Experiment matrix empty')
    return specs


def run_experiments(paths_file, config_file, experiment_file, *, classes=None, dry_run=False, no_resume=False, no_combined=False):
    base = load_configs(paths_file,config_file)
    with Path(experiment_file).open(encoding='utf-8') as f:
        exp_cfg = yaml.safe_load(f) or {}
    exp_name = exp_cfg.get('experiment_name','v2_comparison')
    if not exp_name.replace('-','').replace('_','').isalnum():
        raise ValueError('experiment_name must contain only letters/numbers/underscore/dash')
    output_root = Path(base['output']['root']).expanduser()
    root = Path(__file__).resolve().parents[3]
    if not output_root.is_absolute():
        output_root = (root/output_root).resolve()
    cache_root = Path(base['output']['cache_root']).expanduser()
    if not cache_root.is_absolute():
        cache_root = (root/cache_root).resolve()
    exp_root = output_root/exp_name
    all_classes = classes or discover_classes(base)
    specs=plan(base,exp_cfg,all_classes)
    if dry_run:
        print('Experiment:',exp_name,'Classes:',all_classes,'Selection jobs:',len(specs))
        for run_id,c,_,label in specs:
            print(f'  {run_id}: mode={c["selection"]["mode"]} '
                  f'budget={c["selection"]["max_new_images_per_class"]} '
                  f'stage1={c["stage1"]["score"]} augmentation={c["augmentation"]["enabled"]}')
        print('No model, features, or selection was run.')
        return exp_root
    exp_root.mkdir(parents=True,exist_ok=True)
    previous_spec=exp_root/'experiment_spec.json'
    if previous_spec.is_file():
        old=json.loads(previous_spec.read_text(encoding='utf-8'))
        if old.get('classes')!=all_classes:
            raise ValueError('Existing experiment output has a DIFFERENT class set: '
                             f'{old.get("classes")} vs {all_classes}. '
                             'Use a new experiment_name for the seven-class run; '
                             'do not mix single-class smoke tests and full-dataset results.')
    atomic_json(exp_root/'experiment_spec.json',{'experiment':exp_cfg,'classes':all_classes,
        'paths_config':str(Path(paths_file).resolve()),
        'selection_config':str(Path(config_file).resolve())})
    labels=load_label_manifest(base['data'].get('label_manifest'))
    all_snapshots=[]; all_pca=[]; all_runs=[]; all_diagnostics=[]; jobs=[]
    for run_id,c,_,label in specs:
        c['output']['root']=str(exp_root/'selection_runs')
        c['output']['cache_root']=str(cache_root)
        if no_resume:
            c['selection']['resume']=False
        atomic_json(exp_root/'selection_runs'/run_id/'run_config.json', c)
        random.seed(int(c['experiment']['seed']))
        np.random.seed(int(c['experiment']['seed']))
        fcache=FeatureCache(c)
        for cls in all_classes:
            logging.info('Experiment run %s class=%s',run_id,cls)
            groups=build_class_records(c,cls,labels)
            groups['candidate']=[r for r in groups['candidate'] if r.label!='confirmed_abnormal']
            state=run_class(c,cls,features=fcache,groups=groups)
            cp_path=Path(c['output']['root'])/run_id/'training_snapshots'/cls/'checkpoints.csv'
            if cp_path.is_file():
                checkpoints=read_csv(cp_path)
            else:
                # Export disabled, still valid selection but no K files.
                checkpoints=[]
            pca_rows=evaluate_checkpoints(c,cls,groups,state,fcache,checkpoints)
            for pr in pca_rows:
                all_pca.append({'run_id':run_id,'mode':label,'selection_mode':c['selection']['mode'],
                                'seed':c['experiment']['seed'],**pr})
            for cp in checkpoints:
                all_snapshots.append({'run_id':run_id,'mode':label,'selection_mode':c['selection']['mode'],
                    'seed':c['experiment']['seed'],**cp})
            all_runs.append({'run_id':run_id,'mode':label,'selection_mode':c['selection']['mode'],
                'class_name':cls,'seed':c['experiment']['seed'],
                'accepted_new':len(state['bootstrap'])+len(state['accepted']),
                'proposals':len(state['attempted']),
                'stop_reason':state['stop_reason'], 'runtime_seconds':state.get('runtime_seconds'),
                'pca_dim':state.get('final_pca_dim'),
                'pca_trial_fit_count':state.get('pca_trial_fit_count',0)})
            # per-accepted-image cumulative time (needed for K vs runtime)
            accepted=0
            for d in state['decisions']:
                all_diagnostics.append({'run_id':run_id,'mode':label,'selection_mode':c['selection']['mode'],
                    'seed':c['experiment']['seed'],'class_name':cls,
                    'stage1_score':c['stage1']['score'],
                    'gate_metric':c['residual_gate']['metric'] if c['selection']['mode'] in ('random_residual','coverage_residual') else c['stage2']['gate_metric'],
                    **d})
                if d.get('status') == 'accept':
                    accepted+=1
                if d.get('status') == 'accept' and accepted>0:
                    all_snapshots.append({'run_id':run_id,'mode':label,'selection_mode':c['selection']['mode'],
                        'seed':c['experiment']['seed'],'class_name':cls,'k':accepted,
                        'status':'progress_only','cumulative_runtime_seconds':d.get('cumulative_runtime_seconds','')})
    save_rows(exp_root/'selection_runs.csv',all_runs)
    save_rows(exp_root/'selection_diagnostics.csv',all_diagnostics)
    save_rows(exp_root/'checkpoint_manifest.csv',
        [row for row in all_snapshots if row.get('status') != 'progress_only'])
    save_rows(exp_root/'selection_progress.csv',
        [row for row in all_snapshots if row.get('status') == 'progress_only'])
    save_rows(exp_root/'pca_evaluation.csv',all_pca)
    # Create explicit downstream jobs. Only one baseline K=0 per class/seed.
    base_jobs={}
    for cp in all_snapshots:
        if cp.get('status')!='reached' or not cp.get('training_root'):
            continue
        key=(cp['class_name'],str(cp['seed']))
        job_id = f"{cp['run_id']}__{cp['class_name']}__K{int(cp['k']):03d}"
        reuse = base_jobs.get(key,'') if int(cp['k']) == 0 else ''
        if int(cp['k']) == 0 and not reuse:
            base_jobs[key] = job_id
        jobs.append({'job_id':job_id,'run_id':cp['run_id'],'mode':cp['mode'],
            'seed':cp['seed'],'class_name':cp['class_name'],'k':cp['k'],
            'training_root':cp['training_root'],
            'baseline_reuse_of':reuse,
            'results_csv':'',  # Fill after independently running SubspaceAD_
            'status':'reuse_baseline' if reuse else 'pending_external_run'})
    save_rows(exp_root/'downstream_jobs.csv',jobs)
    # In addition to v2's per-class snapshots, prepare ONE complete MVTec training
    # root per (selection profile, seed, K). All classes still have independent PCA.
    # The combined jobs are separate from the legacy per-class downstream_jobs.csv.
    combined_cfg=exp_cfg.get('combined_training_sets',{})
    if not no_combined and combined_cfg.get('enabled',True):
        if not base.get('checkpoints',{}).get('export_training_snapshots',True):
            raise ValueError('combined_training_sets requires checkpoints.export_training_snapshots=true')
        method=combined_cfg.get('method','symlink')
        combined=prepare_combined_training_sets(exp_root,method=method,execute=True)
        done=sum(r['status']!='incomplete' for r in combined)
        logging.info('Combined MVTec training roots ready: %d/%d; manifest=%s',
                     done,len(combined),exp_root/'combined_jobs.csv')
    return exp_root
