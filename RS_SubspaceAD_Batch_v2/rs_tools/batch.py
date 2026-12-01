"""External multi-class SubspaceAD runner and cross-walk to original RS v2 analyzer."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import (atomic_csv,atomic_json,current_job_manifest,experiment_spec,
                     fieldnames,numeric_count,read_csv,resolve_category_csv,
                     safe_name,verify_multiclass_csv)

FORBIDDEN={'--train_root','--val_root','--test_root','--outdir',
           '--categories','--seed','--dataset_name','--k_shot','--batched_zero_shot'}


def load_config(path):
    p=Path(path).expanduser().resolve()
    cfg=json.loads(p.read_text(encoding='utf-8'))
    for x in ('subspacead_dir','val_root','test_root','static_args'):
        if x not in cfg:raise ValueError(f'Missing config {x}')
    if cfg.get('subspacead_seed') is not None:
        seed=cfg['subspacead_seed']
        if isinstance(seed,bool) or not isinstance(seed,int) or seed<0:
            raise ValueError('subspacead_seed must be a nonnegative integer or null')
    if not isinstance(cfg['static_args'],list) or not all(isinstance(x,str) for x in cfg['static_args']):
        raise ValueError('static_args should be list of strings')
    bad=[x for x in cfg['static_args'] if x.split('=',1)[0] in FORBIDDEN]
    if bad:raise ValueError(f'Batch-managed options forbidden in static_args: {bad}')
    return cfg


def choose_jobs(rows,modes=None,seeds=None,k='final'):
    filtered=[r for r in rows if (not modes or r['mode'] in modes or r['run_id'] in modes)
              and (not seeds or str(r['seed']) in [str(s) for s in seeds])]
    filtered=[r for r in filtered if r['status']!='incomplete']
    if k=='final':
        largest={}
        for r in filtered:
            key=(r['run_id'],r['seed'])
            largest[key]=max(largest.get(key,-1),int(r['k']))
        filtered=[r for r in filtered if int(r['k'])==largest[(r['run_id'],r['seed'])]]
    elif k!='all':
        target=int(k)
        filtered=[r for r in filtered if int(r['k'])==target]
    # If filtered K00 only references a seed-level baseline owner, pull in the owner.
    lookup={r['job_id']:r for r in rows}
    ids={r['job_id'] for r in filtered}
    for r in list(filtered):
        owner=r.get('baseline_reuse_of','')
        if owner and owner not in ids:
            if owner not in lookup:raise ValueError(f'Baseline owner not found: {owner}')
            filtered.append(lookup[owner]);ids.add(owner)
    return sorted(filtered,key=lambda r:(int(r['seed']),int(r['k']),r['mode']))


def real_jobs(rows):
    return [r for r in rows if not r.get('baseline_reuse_of','')]


def validate_train(root,classes):
    root=Path(root).resolve()
    if not root.is_dir():raise FileNotFoundError(root)
    actual={p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')}
    if actual!=set(classes):
        raise ValueError(f'Train root class mismatch: expected={classes}, got={sorted(actual)}')
    for cls in classes:
        folder=root/cls/'train'/'good'
        if not folder.is_dir() or not any(p.is_file() for p in folder.iterdir()):
            raise ValueError(f'Missing or empty {folder}')
    # RS v2.1 includes source-image SHA256 fingerprints in every combined root.
    # If a source image is overwritten after export, refuse silently stale results.
    manifest=root/'combined_snapshot.json'
    if manifest.is_file():
        meta=json.loads(manifest.read_text(encoding='utf-8'))
        if meta.get('classes')!=list(classes):
            raise ValueError(f'Combined snapshot class list mismatch: {manifest}')
        for entry in meta.get('sources',[]):
            cls=entry.get('class')
            if cls not in classes:raise ValueError(f'Unexpected class in {manifest}: {cls}')
            expected=entry.get('files',[])
            names={f[0] for f in expected}
            actual={f.name for f in (root/cls/'train'/'good').iterdir() if f.is_file()}
            if names!=actual:
                raise ValueError(f'Changed combined snapshot file listing for {cls}')
            for item in expected:
                if len(item)<4:continue  # older exports may lack content hashes
                image=root/cls/'train'/'good'/item[0]
                sha=hashlib.sha256()
                with image.open('rb') as handle:
                    for block in iter(lambda:handle.read(1024*1024),b''):
                        sha.update(block)
                if sha.hexdigest()!=item[3]:
                    raise ValueError(f'Combined snapshot image changed since export: {image}')


def build_command(job,cfg,root,classes,outdir=None):
    project=Path(cfg['subspacead_dir']).expanduser().resolve()
    if not (project/'main.py').is_file():
        raise FileNotFoundError(f'SubspaceAD main.py missing: {project}')
    train=Path(job['training_root']).resolve()
    validate_train(train,classes)
    for name in ('val_root','test_root'):
        if not Path(cfg[name]).expanduser().is_dir():
            raise FileNotFoundError(f'{name} directory missing: {cfg[name]}')
    output=Path(outdir or Path(root)/'subspacead_multiclass_results'/safe_name(job['job_id'])).resolve()
    cmd=[str(cfg.get('python_bin','python')),'main.py',
         '--dataset_name','wafer', '--train_root',str(train),
         '--val_root',str(Path(cfg['val_root']).expanduser().resolve()),
         '--test_root',str(Path(cfg['test_root']).expanduser().resolve()),
         '--seed',str(job['seed'] if cfg.get('subspacead_seed') is None else cfg['subspacead_seed']),*cfg['static_args'],
         '--outdir',str(output)]
    # Deliberately no --categories: SubspaceAD discovers all classes within train_root.
    return cmd,project,output


def config_signature(job,cfg,classes):
    """Identity of the downstream evaluation policy (for safe resume).
    Does not hash huge DINO checkpoints; users must keep their checkpoint fixed.
    """
    project=Path(cfg['subspacead_dir']).expanduser().resolve()
    main=project/'main.py'
    main_digest=hashlib.sha256(main.read_bytes()).hexdigest() if main.is_file() else 'missing'
    data={'train_root':str(Path(job['training_root']).resolve()),
          'classes':list(classes),
          'subspacead_dir':str(project), 'main_sha256':main_digest,
          'val_root':str(Path(cfg['val_root']).expanduser().resolve()),
          'test_root':str(Path(cfg['test_root']).expanduser().resolve()),
          'seed':str(job['seed'] if cfg.get('subspacead_seed') is None else cfg['subspacead_seed']),
          'static_args':cfg['static_args'],
          'combined_snapshot_sha256': hashlib.sha256((Path(job['training_root'])/'combined_snapshot.json').read_bytes()).hexdigest()
              if (Path(job['training_root'])/'combined_snapshot.json').is_file() else None}
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode('utf-8')).hexdigest()


def _new_output(p):
    if not p.exists():return p
    for n in range(1,10000):
        candidate=p.parent/f'{p.name}__retry_{n:03d}'
        if not candidate.exists():return candidate
    raise RuntimeError(f'Exceeded retry directory suffix limit: {p}')


def _row_owner(rows,job):
    owner=job.get('baseline_reuse_of','')
    return next((r for r in rows if r['job_id']==owner),None) if owner else job


def run_batch(root,config,*,modes=None,seeds=None,k='final',execute=False,limit=0,
              rerun=False,continue_on_error=False):
    root=Path(root).resolve()
    classes=experiment_spec(root)
    mf,rows,cols=current_job_manifest(root)
    if 'subspacead_signature' not in cols:
        cols.append('subspacead_signature')
        for r in rows:r.setdefault('subspacead_signature','')
    chosen=real_jobs(choose_jobs(rows,modes,seeds,k))
    if limit:chosen=chosen[:limit]
    cfg=load_config(config)
    print(f'Jobs: {len(chosen)}, classes: {classes}, K: {k}, execute: {execute}',flush=True)
    if not chosen:
        return 0
    if not execute:
        for r in chosen:
            print(f'  {r["mode"]} seed={r["seed"]} K={r["k"]}  {r["job_id"]}')
        try:
            cmd,_,_=build_command(chosen[0],cfg,root,classes)
            print('Example command:\n',shlex.join(cmd))
        except (OSError,ValueError) as exc:
            print('Configuration check:',str(exc))
        print('Preview only. Add --execute to run SubspaceAD.')
        return 0
    logs=root/'subspacead_multiclass_logs';logs.mkdir(parents=True,exist_ok=True)
    failures=0
    for i,r in enumerate(chosen,1):
        validate_train(r['training_root'],classes)
        signature=config_signature(r,cfg,classes)
        expected=r.get('results_csv','').strip()
        prior_signature=r.get('subspacead_signature','').strip()
        if expected and prior_signature and prior_signature!=signature and not rerun:
            raise ValueError(f'SubspaceAD configuration changed for {r["job_id"]}; '
                             'use --rerun (and do not mix results from different policies)')
        if expected and not prior_signature:
            print(f'WARNING: {r["job_id"]} result has no recorded config signature; verify manually')
        if expected and not rerun:
            try:
                verify_multiclass_csv(expected,classes)
                print(f'[{i}/{len(chosen)}] SKIP completed {r["job_id"]}',flush=True)
                continue
            except (OSError,ValueError) as exc:
                print(f'Existing result invalid: {exc}; trying re-run')
        try:
            base=root/'subspacead_multiclass_results'/safe_name(r['job_id'])
            if base.exists() and not rerun:
                try:
                    found,_=verify_multiclass_csv(base,classes)
                    r['results_csv']=found
                    r['subspacead_signature']=signature
                    atomic_csv(mf,rows,cols)
                    print(f'[{i}/{len(chosen)}] RECOVER {found}',flush=True)
                    continue
                except (OSError,ValueError):
                    base=_new_output(base)
            elif rerun:
                base=_new_output(base)
            cmd,cwd,out=build_command(r,cfg,root,classes,base)
            log=logs/f'{safe_name(r["job_id"])}__{out.name}.log'
            print(f'[{i}/{len(chosen)}] RUN {r["mode"]} seed={r["seed"]} K={r["k"]}\n{shlex.join(cmd)}',flush=True)
            began=time.monotonic()
            with log.open('w',encoding='utf-8') as f:
                f.write(f'Command: {shlex.join(cmd)}\n');f.flush()
                proc=subprocess.Popen(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      text=True,errors='replace',bufsize=1)
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line,end='',flush=True);f.write(line)
                rc=proc.wait();f.write(f'\nExit: {rc}, Seconds: {time.monotonic()-began:.3f}\n')
            if rc!=0:raise RuntimeError(f'SubspaceAD exited {rc}, log={log}')
            found,_=verify_multiclass_csv(out,classes)
            r['results_csv']=found
            r['subspacead_signature']=signature
            atomic_csv(mf,rows,cols)
            print(f'  SUCCESS {found}',flush=True)
        except (OSError,ValueError,RuntimeError) as exc:
            failures+=1
            print(f'  FAILED {r["job_id"]}: {exc}',file=sys.stderr)
            if not continue_on_error:break
    return 1 if failures else 0


def bind_existing(root,*,mapping_csv=None,results_root=None,modes=None,seeds=None,
                  k='final',execute=False,replace=False):
    root=Path(root).resolve();classes=experiment_spec(root)
    mf,rows,cols=current_job_manifest(root)
    chosen=real_jobs(choose_jobs(rows,modes,seeds,k))
    if not chosen:raise ValueError('No jobs to bind')
    explicit={}
    if mapping_csv:
        for m in read_csv(mapping_csv):
            if m.get('job_id'):key=m['job_id']
            else:
                if not all(m.get(x) for x in ('mode','seed','k')):
                    raise ValueError('Mapping row needs job_id or mode+seed+k')
                candidates=[r['job_id'] for r in chosen if
                            r['mode']==m['mode'] and str(r['seed'])==str(m['seed']) and int(r['k'])==int(m['k'])]
                if len(candidates)!=1:raise ValueError(f'Ambiguous mapping row: {m}')
                key=candidates[0]
            if key in explicit:raise ValueError(f'Duplicate result mapping for {key}')
            explicit[key]=m['results_csv']
    elif results_root:
        base=Path(results_root).expanduser().resolve()
        if not base.is_dir():raise FileNotFoundError(base)
        # Only final-K can be inferred from seven mode-named folders safely.
        if k=='all':raise ValueError('Folder auto-binding with --k all is ambiguous; use mapping CSV')
        for r in chosen:
            aliases=[r['mode'],r['run_id']]
            found=[base/name for name in aliases if (base/name).is_dir()]
            if len(found)!=1:raise ValueError(f'{r["job_id"]}: need unique {aliases} folder under {base}, found {found}')
            explicit[r['job_id']]=str(found[0])
    else:
        raise ValueError('Specify mapping_csv or results_root')
    updates=[]
    for r in chosen:
        if r['job_id'] not in explicit:
            continue
        found,_=verify_multiclass_csv(explicit[r['job_id']],classes)
        old=r.get('results_csv','')
        if old and str(Path(old).resolve())!=str(Path(found).resolve()) and not replace:
            raise ValueError(f'Already bound {r["job_id"]} -> {old}; use --replace')
        updates.append((r,found))
    for r,found in updates:
        print(f'BIND {r["mode"]} K={r["k"]} -> {found}')
    if not execute:
        print('Preview only. Add --execute to update combined_jobs.csv.')
        return len(updates)
    if not updates:raise ValueError('No matching results to bind')
    for r,found in updates:r['results_csv']=found
    atomic_csv(mf,rows,cols)
    return len(updates)


def sync_v2(root,replace=False):
    """Populate existing RS v2 per-class result manifest with shared multi-class CSV paths.

    v2 import_results/plots are then reused, never rewritten.
    """
    root=Path(root).resolve();classes=experiment_spec(root)
    jobs={r['job_id']:r for r in current_job_manifest(root)[1]}
    v2_path=root/'downstream_jobs.csv'
    if not v2_path.is_file():raise FileNotFoundError(v2_path)
    rows=read_csv(v2_path)
    cols=fieldnames(v2_path)
    changed=0;conflicts=[]
    for r in rows:
        if r['class_name'] not in classes:raise ValueError('Foreign class in v2 downstream manifest')
        job_id=f'{r["run_id"]}__K{int(r["k"]):03d}'
        job=jobs.get(job_id)
        if not job or job['status']=='incomplete':continue
        # K0 shared baseline is recorded against only one owning combined job.
        source=job
        if job.get('baseline_reuse_of'):
            source=jobs.get(job['baseline_reuse_of'])
            if source is None:raise ValueError(f'Missing baseline owner {job["baseline_reuse_of"]}')
        path=source.get('results_csv','')
        if not path:continue
        verify_multiclass_csv(path,classes)
        prior=r.get('results_csv','')
        if prior and str(Path(prior).resolve())!=str(Path(path).resolve()) and not replace:
            conflicts.append((r['job_id'],prior,path));continue
        if prior!=path:
            r['results_csv']=path;changed+=1
    if conflicts:
        raise ValueError(f'{len(conflicts)} existing RS v2 results conflict with combined results; '
                         f'first conflict={conflicts[0]}; pass --replace only if intended')
    if changed:
        backup=v2_path.with_suffix('.csv.before_multiclass.bak')
        if not backup.exists():shutil.copy2(v2_path,backup)
        atomic_csv(v2_path,rows,cols)
    return changed


def invoke_v2_analyzer(root,selector_root):
    rs=Path(selector_root).expanduser().resolve()
    analyzer=rs/'scripts'/'analyze_results.py'
    if not analyzer.is_file():
        raise FileNotFoundError(f'RS v2 analyzer not found: {analyzer}')
    cmd=[sys.executable,str(analyzer),'--experiment-root',str(Path(root).resolve())]
    print('Reusing RS v2 analyzer:',shlex.join(cmd),flush=True)
    subprocess.run(cmd,check=True)
