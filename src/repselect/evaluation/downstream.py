"""Import (do NOT run) existing SubspaceAD_ category_results.csv outputs.
Reject ambiguous result directories and mismatched categories; never invent metrics.
"""
import csv
from pathlib import Path
import math
import pandas as pd
from ..utils.io import save_rows


def resolve_csv(location):
    p=Path(location).expanduser()
    if p.is_file():
        if p.name != 'category_results.csv':
            raise ValueError(f'Expected category_results.csv, received {p}')
        return p
    if p.is_dir():
        found=list(p.rglob('category_results.csv'))
        if len(found)!=1:
            raise ValueError(f'{p}: expected EXACTLY 1 category_results.csv; got {len(found)}')
        return found[0]
    raise FileNotFoundError(f'SubspaceAD result path not found: {location}')


def _safe_rate(n,d):
    return float(n/d) if d else float('nan')


def metrics_from_csv(path, class_name):
    p=resolve_csv(path)
    with p.open(newline='',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r.get('category')==class_name]
    if len(rows)!=1:
        raise ValueError(f'{p}: required exactly one category={class_name!r}, found {len(rows)}')
    r=rows[0]
    TP,TN,FP,FN=[int(float(r[k])) for k in ('TP','TN','FP','FN')]
    out={'TP':TP,'TN':TN,'FP':FP,'FN':FN,
         'recall':_safe_rate(TP,TP+FN),
         'fpr':_safe_rate(FP,FP+TN),
         'precision':_safe_rate(TP,TP+FP),
         'accuracy':_safe_rate(TP+TN,TP+TN+FP+FN),
         'f1':_safe_rate(2*TP,2*TP+FP+FN),
         'test_good_count':FP+TN,'test_bad_count':TP+FN,
         'category_results_csv':str(p.resolve())}
    for key,new in [('Image_AUROC','image_auroc'),('Image_AUPR','image_aupr'),
                    ('pca_dim','downstream_pca_dim'),('threshold','threshold')]:
        value=r.get(key,'')
        try:
            out[new]=float(value)
        except (ValueError,TypeError):
            out[new]=float('nan')
    return out


def import_results(experiment_root, manifest=None):
    root=Path(experiment_root).resolve()
    path=Path(manifest) if manifest else root/'downstream_jobs.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Downstream job manifest missing: {path}')
    with path.open(newline='',encoding='utf-8-sig') as f:
        jobs=list(csv.DictReader(f))
    cache={}
    out=[]
    # Resolve directly supplied results before inherited K=0 shared baselines.
    for row in jobs:
        if row.get('results_csv','').strip():
            cache[row['job_id']]=metrics_from_csv(row['results_csv'],row['class_name'])
    for row in jobs:
        source_id=row.get('baseline_reuse_of','') or row['job_id']
        if source_id in cache:
            out.append({**row,**cache[source_id],'result_status':'imported'})
        else:
            out.append({**row,'result_status':'missing'})
    save_rows(root/'downstream_imported.csv',out)
    # Join PCA diagnostics by run,class,k; preserve missing downstream values.
    cols=['run_id','class_name','k']
    frame=pd.DataFrame(out)
    pca_file=root/'pca_evaluation.csv'
    if pca_file.is_file() and pca_file.stat().st_size:
        pca=pd.read_csv(pca_file)
        if all(k in pca.columns for k in cols):
            for key in cols:
                frame[key]=frame[key].astype(str)
                pca[key]=pca[key].astype(str)
            frame=frame.merge(pca.drop(columns=[col for col in ('mode','seed') if col in pca]),
                              how='left',on=cols)
    frame.to_csv(root/'experiment_summary.csv',index=False)
    return out
