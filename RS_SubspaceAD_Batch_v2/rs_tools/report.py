"""Only the cross-class statistics missing from RS v2.

Per-class plots, PCA error plots and decision diagnostics remain owned by RS v2.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from .common import (atomic_csv,current_job_manifest,experiment_spec,
                     number,numeric_count,read_csv,verify_multiclass_csv)


def _ratio(a,b):
    return a/b if b>0 else float('nan')


def _mean_full(vals,expected):
    v=[number(x) for x in vals]
    return sum(v)/expected if len(v)==expected and all(math.isfinite(x) for x in v) else float('nan')


def summarize(root):
    """Write per-class and per-run macro/micro CSV from actual 7-class output.

    Returns (long_rows, summary_rows); incomplete/missing jobs are reported not plotted.
    """
    root=Path(root).resolve()
    classes=experiment_spec(root)
    _,jobs,_=current_job_manifest(root)
    byid={r['job_id']:r for r in jobs}
    perclass=[];summary=[]
    cohort={}
    for job in jobs:
        r=job
        base={key:r.get(key,'') for key in ('job_id','run_id','mode','seed','k')}
        source=byid.get(r['baseline_reuse_of'],r) if r.get('baseline_reuse_of') else r
        if source is None:raise ValueError(f'No baseline owner for {r["job_id"]}')
        result=source.get('results_csv','')
        missing_reason=''
        rows=None
        if r['status']=='incomplete':missing_reason='incomplete_training_snapshot'
        elif not result:missing_reason='missing_downstream_result'
        else:
            path,rows=verify_multiclass_csv(result,classes)
        if rows is None:
            summary.append({**base,'status':missing_reason,'class_count':len(classes),
                            'category_results_csv':'', 'macro_recall':'','macro_fpr':'',
                            'macro_image_auroc':'','micro_recall':'','micro_fpr':''})
            continue
        tp=tn=fp=fn=0
        stats=[]
        for cls in classes:
            x=rows[cls]
            counts={k:numeric_count(x[k],f'{cls}/{k}') for k in ('TP','TN','FP','FN')}
            tpt=counts['TP'];tnt=counts['TN'];fpt=counts['FP'];fnt=counts['FN']
            train_key=(cls,str(r['seed']))
            cohort_counts=(tpt+fnt,tnt+fpt)
            if train_key in cohort and cohort[train_key]!=cohort_counts:
                raise ValueError(f'Test cohort changed across methods for {train_key}: '
                                 f'{cohort[train_key]} -> {cohort_counts}. '
                                 'Keep val_root/test_root and categories identical')
            cohort[train_key]=cohort_counts
            tp+=tpt;tn+=tnt;fp+=fpt;fn+=fnt
            row={**base,'status':'imported','class_name':cls,
                 **counts,'recall':_ratio(tpt,tpt+fnt),'fpr':_ratio(fpt,fpt+tnt),
                 'precision':_ratio(tpt,tpt+fpt),
                 'f1':_ratio(2*tpt,2*tpt+fpt+fnt),
                 'image_auroc':number(x.get('Image_AUROC')),
                 'image_aupr':number(x.get('Image_AUPR')),
                 'pca_dim':number(x.get('pca_dim')),
                 'test_good_count':fpt+tnt, 'test_bad_count':tpt+fnt,
                 'category_results_csv':path}
            stats.append(row);perclass.append(row)
        n=len(classes)
        summary.append({**base,'status':'imported','class_count':n,
            'TP':tp,'TN':tn,'FP':fp,'FN':fn,
            'test_good_count':fp+tn,'test_bad_count':tp+fn,
            'macro_recall':_mean_full((x['recall'] for x in stats),n),
            'macro_fpr':_mean_full((x['fpr'] for x in stats),n),
            'macro_precision':_mean_full((x['precision'] for x in stats),n),
            'macro_f1':_mean_full((x['f1'] for x in stats),n),
            'macro_image_auroc':_mean_full((x['image_auroc'] for x in stats),n),
            'macro_image_aupr':_mean_full((x['image_aupr'] for x in stats),n),
            'mean_pca_dim':_mean_full((x['pca_dim'] for x in stats),n),
            'micro_recall':_ratio(tp,tp+fn),'micro_fpr':_ratio(fp,fp+tn),
            'micro_precision':_ratio(tp,tp+fp),
            'micro_f1':_ratio(2*tp,2*tp+fp+fn),
            'category_results_csv':path})
    folder=root/'multiclass_reports';folder.mkdir(exist_ok=True)
    atomic_csv(folder/'per_class_results.csv',perclass,fields=[
        'job_id','run_id','mode','seed','k','status','class_name','TP','TN','FP','FN',
        'recall','fpr','precision','f1','image_auroc','image_aupr','pca_dim',
        'test_good_count','test_bad_count','category_results_csv']) if perclass else None
    atomic_csv(folder/'macro_micro_results.csv',summary,fields=[
        'job_id','run_id','mode','seed','k','status','class_count','TP','TN','FP','FN',
        'test_good_count','test_bad_count','macro_recall','macro_fpr','macro_precision',
        'macro_f1','macro_image_auroc','macro_image_aupr','mean_pca_dim',
        'micro_recall','micro_fpr','micro_precision','micro_f1','category_results_csv'])
    return perclass,summary


def create_plots(root, perclass, summary, heatmap_k=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.backends.backend_pdf import PdfPages
    root=Path(root).resolve()/'multiclass_reports'
    root.mkdir(parents=True,exist_ok=True)
    good=[r for r in summary if r['status']=='imported']
    metrics=[('macro_recall','K_vs_macro_recall','Macro Recall'),
             ('macro_fpr','K_vs_macro_fpr','Macro FPR'),
             ('macro_image_auroc','K_vs_macro_auroc','Macro Image AUROC'),
             ('micro_recall','K_vs_micro_recall','Micro Recall'),
             ('micro_fpr','K_vs_micro_fpr','Micro FPR'),
             ('mean_pca_dim','K_vs_mean_pca_dim','Mean PCA dimension')]
    figures=[]
    for col,basename,ylabel in metrics:
        grouped=defaultdict(lambda:defaultdict(list))
        for r in good:
            y=number(r.get(col));k=int(r['k'])
            if math.isfinite(y):grouped[r['mode']][k].append(y)
        if not grouped:continue
        fig,ax=plt.subplots(figsize=(10,6))
        for mode,points in sorted(grouped.items()):
            xs=sorted(points)
            means=[float(np.mean(points[k])) for k in xs]
            stds=[float(np.std(points[k],ddof=1)) if len(points[k])>1 else 0 for k in xs]
            ax.plot(xs,means,marker='o',label=mode,linewidth=1.8)
            if any(len(points[k])>1 for k in xs):
                ax.fill_between(xs,np.array(means)-stds,np.array(means)+stds,alpha=.12)
        ax.set(title=basename.replace('_',' '),xlabel='Accepted NEW images PER CLASS (K)',ylabel=ylabel)
        ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(root/f'{basename}.png',dpi=180)
        figures.append(fig)
    # All-class mean delta heatmap relative to K0, per seed. Do not mix unequal Ks.
    dataset=defaultdict(dict)
    for r in perclass:
        if r['status']=='imported':
            dataset[(r['mode'],str(r['seed']),int(r['k']))][r['class_name']]=r
    classes=sorted({r['class_name'] for r in perclass})
    modes=sorted({r['mode'] for r in perclass})
    nonzero=sorted({int(r['k']) for r in perclass if int(r['k'])>0})
    if nonzero:
        target=int(heatmap_k) if heatmap_k is not None else max(nonzero)
        values=np.full((len(classes),len(modes)),np.nan)
        for i,cls in enumerate(classes):
            for j,mode in enumerate(modes):
                deltas=[]
                seeds={seed for m,seed,k in dataset if m==mode and k==target}
                for seed in seeds:
                    curr=dataset.get((mode,seed,target),{}).get(cls)
                    base=dataset.get((mode,seed,0),{}).get(cls)
                    if curr and base:
                        v=number(curr['recall'])-number(base['recall'])
                        if math.isfinite(v):deltas.append(100*v)
                if deltas:values[i,j]=float(np.mean(deltas))
        if np.isfinite(values).any():
            vmax=max(1.,float(np.nanmax(np.abs(values))))
            fig,ax=plt.subplots(figsize=(max(9,1.2*len(modes)),max(4,0.7*len(classes)+2)))
            image=ax.imshow(np.ma.masked_invalid(values),cmap='RdBu',vmin=-vmax,vmax=vmax,aspect='auto')
            ax.set_xticks(range(len(modes)),modes,rotation=45,ha='right')
            ax.set_yticks(range(len(classes)),classes)
            for i in range(len(classes)):
                for j in range(len(modes)):
                    v=values[i,j]
                    ax.text(j,i,f'{v:+.1f}' if math.isfinite(v) else 'N/A',
                            ha='center',va='center',fontsize=9,color='black')
            ax.set_title(f'Recall change vs K=0 (percentage points), K={target}; across seeds')
            fig.colorbar(image,ax=ax,label='Delta recall (pp)',shrink=.75)
            fig.tight_layout()
            fig.savefig(root/f'Class_by_method_recall_delta_K{target:03d}.png',dpi=180)
            figures.append(fig)
    if figures:
        with PdfPages(root/'multiclass_overview.pdf') as pdf:
            for fig in figures:
                pdf.savefig(fig);plt.close(fig)
    return len(figures)


def selected_montage(root,k,classes=None,modes=None,limit=40):
    """Optional inspection: show only new images, not original training exemplars."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from .common import current_job_manifest,experiment_spec
    root=Path(root).resolve();expected=experiment_spec(root)
    alljobs=current_job_manifest(root)[1]
    out=root/'multiclass_reports'/'selected_montages';out.mkdir(parents=True,exist_ok=True)
    count=0
    for r in alljobs:
        if int(r['k'])!=int(k) or r['status']=='incomplete':continue
        if modes and r['mode'] not in modes:continue
        base=root/'combined_training_sets'/r['run_id']/'K000'
        cur=Path(r['training_root'])
        for cls in expected:
            if classes and cls not in classes:continue
            folder=cur/cls/'train'/'good'
            original=base/cls/'train'/'good'
            if not folder.is_dir() or not original.is_dir():continue
            initial={p.name for p in original.iterdir() if p.is_file()}
            newfiles=sorted(p for p in folder.iterdir() if p.is_file() and p.name not in initial)[:limit]
            if not newfiles:continue
            cols=min(5,len(newfiles));rows=(len(newfiles)+cols-1)//cols
            fig,axes=plt.subplots(rows,cols,figsize=(cols*2.6,rows*2.7),squeeze=False)
            for ax in axes.flat:ax.axis('off')
            for ax,file in zip(axes.flat,newfiles):
                try:
                    with Image.open(file) as pic:
                        ax.imshow(pic.convert('RGB'))
                    ax.set_title(file.name[-30:],fontsize=7)
                except Exception:
                    ax.set_title('unreadable image',fontsize=7)
            fig.suptitle(f'{r["mode"]} | {cls} | K={k} | seed={r["seed"]}')
            fig.tight_layout()
            fig.savefig(out/f'{r["run_id"]}__{cls}__K{k:03d}.png',dpi=135)
            plt.close(fig);count+=1
    return count
