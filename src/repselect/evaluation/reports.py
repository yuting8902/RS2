"""Standalone CSV/PDF/PNG report generator, never invokes SubspaceAD_."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

METRIC_SPECS=[
    ('recall','K_vs_test_recall','Test Recall (higher is better)'),
    ('fpr','K_vs_test_fpr','Test FPR (lower is better)'),
    ('image_auroc','K_vs_test_auroc','Test Image AUROC (higher is better)'),
    ('mean_residual','K_vs_val_mean_residual','Val/Good PCA mean squared residual'),
    ('p90_residual','K_vs_val_p90_residual','Val/Good PCA P90 squared residual'),
    ('high_error_ratio','K_vs_val_high_error_ratio','Val/Good high-error patch ratio'),
    ('cumulative_runtime_seconds','K_vs_selection_runtime','Selection elapsed time (seconds)'),
]


def _csv(path):
    if not path.is_file() or not path.stat().st_size:
        return pd.DataFrame()
    return pd.read_csv(path)


def _plot(df, metric, title, ylabel, class_name, save_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if df.empty or metric not in df.columns:
        return None
    required={'class_name','mode','k'}
    if not required.issubset(df.columns):
        return None
    frame=df[(df['class_name'].astype(str)==str(class_name))].copy()
    frame['k']=pd.to_numeric(frame['k'],errors='coerce')
    frame[metric]=pd.to_numeric(frame[metric],errors='coerce')
    frame=frame[np.isfinite(frame['k']) & np.isfinite(frame[metric])]
    if frame.empty:
        return None
    fig,ax=plt.subplots(figsize=(9,5.6))
    for name,group in frame.groupby('mode',sort=True):
        grouped=group.groupby('k')[metric].agg(['mean','std','count']).sort_index()
        x=grouped.index.to_numpy(dtype=float)
        y=grouped['mean'].to_numpy(dtype=float)
        ax.plot(x,y,marker='o',linewidth=1.8,label=str(name))
        if (grouped['count']>1).any():
            std=grouped['std'].fillna(0).to_numpy(dtype=float)
            ax.fill_between(x,y-std,y+std,alpha=.1)
    ax.set(xlabel='Accepted new normal images K',ylabel=ylabel,title=f'{class_name}: {title}')
    ax.grid(alpha=.22)
    ax.legend(loc='best',fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path,dpi=175)
    return fig


def generate_reports(experiment_root):
    """Regenerate reports from current CSV; safe before/after downstream import."""
    root=Path(experiment_root).resolve()
    downstream=_csv(root/'downstream_imported.csv')
    pca=_csv(root/'pca_evaluation.csv')
    progress=_csv(root/'selection_progress.csv')
    diagnostics=_csv(root/'selection_diagnostics.csv')
    checkpoints=_csv(root/'checkpoint_manifest.csv')
    runs=_csv(root/'selection_runs.csv')
    classes=set()
    for df in (downstream,pca,progress,checkpoints,runs,diagnostics):
        if 'class_name' in df.columns:
            classes.update(df['class_name'].dropna().astype(str))
    if not classes:
        raise ValueError('No class results to report; run experiments first')
    report_root=root/'reports'
    report_root.mkdir(parents=True,exist_ok=True)
    output={}
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt
    for cls in sorted(classes):
        folder=report_root/cls
        folder.mkdir(parents=True,exist_ok=True)
        figures=[]
        sources={'recall':downstream,'fpr':downstream,'image_auroc':downstream,
                 'mean_residual':pca,'p90_residual':pca,'high_error_ratio':pca,
                 'cumulative_runtime_seconds':progress}
        for metric,filebase,ylabel in METRIC_SPECS:
            fig=_plot(sources[metric],metric,filebase.replace('_',' '),ylabel,cls,
                      folder/(filebase+'.png'))
            if fig is not None:
                figures.append(fig)
        # Diagnostics use proposal iteration (not accepted K), so never mix these x-axes.
        if not diagnostics.empty and {'class_name','mode','iteration'}.issubset(diagnostics.columns):
            source=diagnostics[diagnostics['class_name'].astype(str)==cls].copy()
            source['k']=source['iteration']  # plotting helper expects x named k
            for metric,filename,ylabel in [
                ('gain','Proposal_vs_coverage_gain','Stage 1 score gain'),
                ('common_mean_gain','Proposal_vs_common_mean_coverage_gain','Common mean coverage gain'),
                ('residual_score','Proposal_vs_candidate_residual','Candidate reconstruction residual'),
                ('pca_delta','Proposal_vs_pca_delta','R_good relative PCA improvement')]:
                fig=_plot(source,metric,filename.replace('_',' '),ylabel,cls,folder/(filename+'.png'))
                if fig is not None:
                    figures.append(fig)
        if figures:
            with PdfPages(folder/'experiment_report.pdf') as pdf:
                for fig in figures:
                    pdf.savefig(fig)
                    plt.close(fig)
        report_rows=[]
        if not downstream.empty and 'class_name' in downstream:
            report_rows=downstream[downstream['class_name'].astype(str)==cls].to_dict('records')
        output[cls]={'plots':len(figures),'downstream_imported':sum(
           str(r.get('result_status'))=='imported' for r in report_rows)}
    (report_root/'report_status.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    return output
