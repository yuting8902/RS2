"""IO and checks for the standalone RS v2 -> multi-class SubspaceAD tools.

No imports from RepresentativeSelection or SubspaceAD projects.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fieldnames(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return csv.DictReader(f).fieldnames or []


def atomic_csv(path, rows, fields=None):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    fields=list(fields or dict.fromkeys(k for r in rows for k in r))
    if not fields:
        raise ValueError(f'Cannot write CSV without columns: {path}')
    fd,tmp=tempfile.mkstemp(prefix='.tmp_rs_',suffix='.csv',dir=str(path.parent))
    try:
        with os.fdopen(fd,'w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            w.writeheader(); w.writerows(rows)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def atomic_json(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.tmp_rs_',suffix='.json',dir=str(path.parent))
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f,indent=2,ensure_ascii=False)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def safe_name(s):
    if not isinstance(s,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+',s) or s in ('.','..'):
        raise ValueError(f'Unsafe identifier: {s!r}')
    return s


def experiment_spec(root):
    p=Path(root)/'experiment_spec.json'
    if not p.is_file():
        raise FileNotFoundError(f'Missing RS v2 experiment_spec.json: {p}')
    x=json.loads(p.read_text(encoding='utf-8'))
    names=x.get('classes',[])
    if not isinstance(names,list) or not names:
        raise ValueError('experiment_spec.json has no explicit class list; cannot safely combine classes')
    if len(set(names))!=len(names):
        raise ValueError('Duplicate class in experiment_spec.json')
    return [safe_name(c) for c in names]


def load_source_manifest(root):
    root=Path(root).resolve()
    cp=root/'checkpoint_manifest.csv'
    if not cp.is_file():
        raise FileNotFoundError(f'Missing RS v2 checkpoint_manifest.csv: {cp}')
    rows=read_csv(cp)
    need={'run_id','mode','seed','class_name','k','status','training_root'}
    if rows and need-set(rows[0]):
        raise ValueError(f'checkpoint_manifest.csv missing {need-set(rows[0])}')
    expected=experiment_spec(root)
    groups=defaultdict(dict)
    for r in rows:
        run_id=safe_name(r['run_id']); safe_name(r['class_name']); safe_name(str(r['mode']))
        if r['class_name'] not in expected:
            raise ValueError(f'Unknown class in RS manifest: {r["class_name"]}')
        k=int(r['k']); seed=int(r['seed'])
        if k<0:raise ValueError('Negative K')
        key=(run_id,str(seed),k)
        if r['class_name'] in groups[key]:
            raise ValueError(f'Duplicate class snapshot for {key} {r["class_name"]}')
        groups[key][r['class_name']]=r
    return expected,groups


def numeric_count(value,key):
    try:
        f=float(value)
        if not math.isfinite(f) or f<0 or int(f)!=f:
            raise ValueError()
        return int(f)
    except (ValueError,TypeError):
        raise ValueError(f'Invalid count {key}: {value!r}') from None


def number(value):
    try:
        f=float(value)
        return f if math.isfinite(f) else float('nan')
    except (TypeError,ValueError):
        return float('nan')


def resolve_category_csv(path):
    p=Path(path).expanduser().resolve()
    if p.is_file():
        if p.name!='category_results.csv':
            raise ValueError(f'Expected category_results.csv: {p}')
        return p
    if p.is_dir():
        found=list(p.rglob('category_results.csv'))
        if len(found)==1:return found[0]
        raise ValueError(f'Expected exactly 1 category_results.csv within {p}, got {len(found)}')
    raise FileNotFoundError(p)


def verify_multiclass_csv(path, classes):
    """Fail on partial or foreign classes; MacroAvg isn't a real category."""
    p=resolve_category_csv(path)
    raw=read_csv(p)
    by={}
    for r in raw:
        cls=r.get('category','').strip()
        if cls=='MacroAvg':continue
        if cls in by:raise ValueError(f'{p}: duplicated category {cls}')
        by[cls]=r
    if set(by)!=set(classes):
        raise ValueError(f'{p}: category mismatch; missing={sorted(set(classes)-set(by))}, '
                         f'extra={sorted(set(by)-set(classes))}')
    for cls,r in by.items():
        for col in ('TP','TN','FP','FN'):
            if col not in r:raise ValueError(f'{p}: missing {col}')
            numeric_count(r[col], f'{cls}/{col}')
    return str(p),by


def current_job_manifest(root):
    root=Path(root).resolve()
    p=root/'combined_jobs.csv'
    if not p.is_file():
        raise FileNotFoundError(f'Create combined jobs first with prepare: {p}')
    rows=read_csv(p)
    ids=[r['job_id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate combined job_id')
    return p,rows,fieldnames(p)


def verify_unambiguous_mode(rows):
    modes=defaultdict(set)
    for r in rows:
        modes[(r['mode'],r['seed'])].add(r['run_id'])
    # Duplicate user-facing mode labels are allowed only when distinct seed; profiles in v2 should be unique.
    duplicates={k:v for k,v in modes.items() if len(v)>1}
    if duplicates:
        raise ValueError(f'Duplicate profile label for same seed: {duplicates}; use explicit RS profile names')
