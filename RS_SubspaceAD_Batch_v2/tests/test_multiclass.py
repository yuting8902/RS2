"""Seven-class external SubspaceAD integration in a tiny FAKE server.
The real third-stage source is not imported and a H100 is not required.
"""
import csv
import json
from pathlib import Path
import pytest

from rs_tools.batch import run_batch, sync_v2, choose_jobs, build_command, load_config
from rs_tools.report import summarize, create_plots
from rs_tools.common import read_csv, verify_multiclass_csv

CLASSES=[f'class{i}' for i in range(1,8)]


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def case(tmp_path):
    root=tmp_path/'v2exp';root.mkdir()
    (root/'experiment_spec.json').write_text(json.dumps({'classes':CLASSES}))
    rows=[]; perclass=[]
    for name in ['random_only','coverage_gate']:
        for k in [0,2]:
            train=root/'combined_training_sets'/f'{name}_seed42'/f'K{k:03d}'
            for cls in CLASSES:
                path=train/cls/'train'/'good'
                path.mkdir(parents=True)
                (path/'init.png').write_bytes(b'normal')
                for i in range(k): (path/f'new{i}.png').write_bytes(b'normal')
                perclass.append({'job_id':f'{name}__{cls}__K{k:03d}','run_id':f'{name}_seed42','mode':name,
                    'seed':42,'class_name':cls,'k':k,'training_root':str(train),
                    'baseline_reuse_of':'','results_csv':''})
            baseline='random_only_seed42__K000' if name=='coverage_gate' and k==0 else ''
            rows.append({'job_id':f'{name}_seed42__K{k:03d}','run_id':f'{name}_seed42',
                         'mode':name,'seed':42,'k':k,'classes':';'.join(CLASSES),
                         'class_count':len(CLASSES),'status':'reuse_baseline' if baseline else 'created',
                         'missing_classes':'','training_root':str(train),
                         'results_csv':'','baseline_reuse_of':baseline})
    write_csv(root/'combined_jobs.csv',rows)
    write_csv(root/'downstream_jobs.csv',perclass)
    server=tmp_path/'fake_subspacead';server.mkdir()
    (server/'main.py').write_text('''
import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--train_root',required=True)
p.add_argument('--val_root',required=True)
p.add_argument('--test_root',required=True)
p.add_argument('--outdir',required=True)
p.add_argument('--seed')
args,extra=p.parse_known_args()
assert '--categories' not in extra, 'Multi-class batch must not restrict --categories'
train=Path(args.train_root)
classes=sorted(p.name for p in train.iterdir() if p.is_dir())
assert len(classes)==7, classes
out=Path(args.outdir)/'subdir';out.mkdir(parents=True,exist_ok=True)
with (out/'category_results.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['category','TP','TN','FP','FN','Image_AUROC','Image_AUPR','pca_dim','threshold'])
    for c in classes:
        w.writerow([c,9,19,1,1,.95,.94,600,12.0])
    w.writerow(['MacroAvg','','','','',.95,.94,'',''])
''',encoding='utf-8')
    for p in ('val','test'):(tmp_path/p).mkdir()
    cfg=tmp_path/'config.json'
    cfg.write_text(json.dumps({'subspacead_dir':str(server),'python_bin':'python',
                  'val_root':str(tmp_path/'val'),'test_root':str(tmp_path/'test'),
                  'static_args':['--aug_list','rotate','--aug_count','30']}))
    return root,cfg


def test_multiclass_batch_runs_and_reports(tmp_path):
    root,cfg=case(tmp_path)
    assert len(choose_jobs(read_csv(root/'combined_jobs.csv'),k='all'))==4
    assert run_batch(root,cfg,k='all',execute=False)==0
    assert run_batch(root,cfg,k='all',execute=True)==0
    jobs=read_csv(root/'combined_jobs.csv')
    # exactly 3 real SubspaceAD invocations: shared K=0 + two final K=2
    real=[r for r in jobs if not r['baseline_reuse_of']]
    assert len(real)==3
    assert all(r['results_csv'] for r in real)
    for r in real:
        path,by=verify_multiclass_csv(r['results_csv'],CLASSES)
        assert len(by)==7
    # Resume must not rerun and must not discard previous mappings.
    assert run_batch(root,cfg,k='all',execute=True)==0
    assert [r['results_csv'] for r in read_csv(root/'combined_jobs.csv')]==[r['results_csv'] for r in jobs]
    assert sync_v2(root)>0
    rows=read_csv(root/'downstream_jobs.csv')
    assert all(r['results_csv'] for r in rows)
    perclass,summary=summarize(root)
    imported=[r for r in summary if r['status']=='imported']
    assert len(imported)==4
    assert all(r['macro_recall']==pytest.approx(.9) for r in imported)
    assert all(r['macro_fpr']==pytest.approx(.05) for r in imported)
    assert all(r['micro_recall']==pytest.approx(.9) for r in imported)
    assert all(r['micro_fpr']==pytest.approx(.05) for r in imported)
    assert len(perclass)==28
    assert create_plots(root,perclass,summary)>=3
    assert (root/'multiclass_reports'/'K_vs_macro_recall.png').is_file()
    assert (root/'multiclass_reports'/'multiclass_overview.pdf').is_file()


def test_rejects_incomplete_multiclass_result(tmp_path):
    root,cfg=case(tmp_path)
    bad=tmp_path/'bad'/'category_results.csv'
    write_csv(bad,[{'category':'class1','TP':1,'TN':1,'FP':0,'FN':0}])
    with pytest.raises(ValueError,match='category mismatch'):
        verify_multiclass_csv(bad,CLASSES)


def test_multiclass_command_has_no_categories_and_validates_all_classes(tmp_path):
    root,cfg=case(tmp_path)
    job=read_csv(root/'combined_jobs.csv')[1]
    cmd,work,out=build_command(job,load_config(cfg),root,CLASSES)
    assert '--categories' not in cmd
    assert cmd[cmd.index('--train_root')+1]==job['training_root']
    assert '--aug_list' in cmd and cmd[cmd.index('--aug_list')+1]=='rotate'
    cfg_data=load_config(cfg)
    cfg_data['subspacead_seed']=42
    job_other_seed=dict(job,seed='2026')
    cmd_fixed,_,_=build_command(job_other_seed,cfg_data,root,CLASSES)
    assert cmd_fixed[cmd_fixed.index('--seed')+1]=='42'
    (Path(job['training_root'])/'class7'/'train'/'good'/'init.png').unlink()
    (Path(job['training_root'])/'class7'/'train'/'good'/'new0.png').unlink()
    (Path(job['training_root'])/'class7'/'train'/'good'/'new1.png').unlink()
    with pytest.raises(ValueError,match='Missing or empty'):
        build_command(job,load_config(cfg),root,CLASSES)


def test_downstream_policy_signature_blocks_accidental_old_result_reuse(tmp_path):
    root,cfg=case(tmp_path)
    assert run_batch(root,cfg,k=2,execute=True)==0
    jobs=read_csv(root/'combined_jobs.csv')
    assert all(r.get('subspacead_signature') for r in jobs if int(r['k'])==2)
    current=json.loads(cfg.read_text())
    current['static_args']+=['--topk_frac','0.01']
    cfg.write_text(json.dumps(current))
    with pytest.raises(ValueError,match='configuration changed'):
        run_batch(root,cfg,k=2,execute=True)
