"""Prepare all-class MVTec training roots from RS v2 per-class K snapshots."""
from __future__ import annotations

import json
import hashlib
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from .common import (atomic_csv,atomic_json,experiment_spec,load_source_manifest,
                     safe_name,verify_unambiguous_mode,read_csv)


IMAGE_EXTS={'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}


def snapshot_files(source, cls):
    source=Path(source).expanduser().resolve()
    folder=source/cls/'train'/'good'
    if not folder.is_dir():
        raise ValueError(f'RS snapshot missing {cls}/train/good: {source}')
    files=sorted(x for x in folder.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f'RS snapshot has no images: {folder}')
    if any(x.is_symlink() and not x.exists() for x in folder.iterdir()):
        raise ValueError(f'Broken symlink in {folder}')
    return files


def _materialize(src,dst,method):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if method=='symlink':
        dst.symlink_to(src.resolve())
    elif method=='hardlink':
        os.link(src.resolve(),dst)
    elif method=='copy':
        shutil.copy2(src,dst)
    else:
        raise ValueError(f'Unknown file method {method}')


def _sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(row_sources,classes,k):
    # Source RS snapshot contents are immutable by design; mapping file names and sizes catches accidental changes.
    items=[]
    for cls in classes:
        source=Path(row_sources[cls]['training_root'])
        files=snapshot_files(source,cls)
        items.append({'class':cls,'source':str(source.resolve()),
                      'files':[[p.name,int(p.stat().st_size),str(p.resolve()),_sha256_file(p)] for p in files]})
    return {'classes':classes,'k':k,'sources':items}


def materialize_combined(root, row_sources, classes, run_id, seed, k, method, force=False):
    target=Path(root)/'combined_training_sets'/run_id/f'K{k:03d}'
    desc=fingerprint(row_sources,classes,k)
    desc.update({'run_id':run_id,'seed':seed,'file_method':method})
    if target.exists():
        meta=target/'combined_snapshot.json'
        if meta.is_file():
            try:
                old=json.loads(meta.read_text(encoding='utf-8'))
                # Retain existing valid export regardless of copy type; sources must match.
                if all(old.get(x)==desc.get(x) for x in ('classes','k','sources','run_id','seed','file_method')):
                    if all(snapshot_files(target,cls) for cls in classes):
                        return str(target.resolve()), 'reused'
            except (ValueError,OSError):
                pass
        if not force:
            raise ValueError(f'Combined output exists but no longer matches sources: {target}; '
                             f'use --force only if safe to regenerate')
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.K{k:03d}_building_',dir=str(target.parent)))
    try:
        for cls in classes:
            for src in snapshot_files(row_sources[cls]['training_root'],cls):
                _materialize(src,tmp/cls/'train'/'good'/src.name,method)
        atomic_json(tmp/'combined_snapshot.json',desc)
        for cls in classes:snapshot_files(tmp,cls)
        if target.exists():shutil.rmtree(target)
        os.replace(tmp,target)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return str(target.resolve()), 'created'


def _baseline_signature(row, classes):
    """K=0 sharing is safe only when ALL input images match by content.
    A repeated class/seed is not sufficient when an experiment overrides inputs.
    """
    sig=[]
    for cls in classes:
        folder=Path(row['training_root'])/cls/'train'/'good'
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            h=hashlib.sha256()
            with p.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):
                    h.update(block)
            sig.append((cls,p.name,h.hexdigest()))
    return tuple(sig)


def prepare(exp_root, method='symlink', execute=False, force=False):
    """Returns new combined manifest, job plan. Non-destructive preview by default."""
    root=Path(exp_root).resolve()
    classes, grouped=load_source_manifest(root)
    result=[]
    for (run_id,seed,k),snap in sorted(grouped.items(),key=lambda kv:(kv[0][1],kv[0][0],kv[0][2])):
        mode=next(iter(snap.values()))['mode']
        if len({r['mode'] for r in snap.values()})!=1:
            raise ValueError(f'Mixed mode labels for {run_id} K={k}')
        missing=[c for c in classes if c not in snap or snap[c]['status']!='reached' or not snap[c]['training_root']]
        row={'job_id':f'{run_id}__K{k:03d}', 'run_id':run_id, 'mode':mode,
             'seed':seed, 'k':str(k), 'classes':';'.join(classes),
             'class_count':len(classes), 'status':'ready' if not missing else 'incomplete',
             'missing_classes':';'.join(missing),'training_root':'','results_csv':'',
             'baseline_reuse_of':''}
        if not missing:
            if execute:
                row['training_root'],status=materialize_combined(root,snap,classes,run_id,seed,k,method,force)
                row['status']=status
            else:
                row['training_root']=str((root/'combined_training_sets'/run_id/f'K{k:03d}').resolve())
        result.append(row)
    verify_unambiguous_mode(result)
    # One K=0 baseline per seed; do not reuse across seeds due to stochastic SubspaceAD rotation.
    baseline={}
    for r in sorted(result,key=lambda x:(x['seed'],x['run_id'])):
        if int(r['k'])==0 and r['status']!='incomplete':
            if not execute:
                # In preview mode the destination may not exist yet; don't guess.
                continue
            signature=_baseline_signature(r,classes)
            key=(str(r['seed']),signature)
            old=baseline.get(key)
            if old:
                r['baseline_reuse_of']=old
                r['status']='reuse_baseline'
            else:
                baseline[key]=r['job_id']
    if not execute:return result
    old_jobs={}
    p=root/'combined_jobs.csv'
    if p.is_file():
        for x in read_csv(p):old_jobs[x['job_id']]=x
    for r in result:
        old=old_jobs.get(r['job_id'])
        if not old or not old.get('results_csv'):continue
        if r['status']=='incomplete':
            raise ValueError(f'Existing completed job now incomplete: {r["job_id"]}')
        # Existing result must still correspond to same training data / mode.
        if old.get('training_root')!=r['training_root'] or old.get('classes')!=r['classes']:
            raise ValueError(f'Combined training root changed for completed job {r["job_id"]}; '
                             'do not silently reuse prior downstream result')
        r['results_csv']=old['results_csv']
    atomic_csv(root/'combined_manifest.csv', result)
    atomic_csv(root/'combined_jobs.csv',result)
    return result
