#!/usr/bin/env python3
"""Standalone multi-class add-on for RepresentativeSelection v2 and SubspaceAD.

Source projects are NEVER imported or modified by this script's selection or batch
execution. The optional `analyze` action invokes the unmodified RS v2 analyzer as
an EXTERNAL subprocess to avoid duplicating its per-class reporting.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from rs_tools.combine import prepare
from rs_tools.batch import (run_batch,bind_existing,sync_v2,invoke_v2_analyzer,
                            choose_jobs,current_job_manifest)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description='RS v2 -> combined 7-class train roots -> SubspaceAD batch -> macro reports')
    sub=p.add_subparsers(dest='action',required=True)
    for name in ('prepare','plan','run','bind','analyze','montage'):
        s=sub.add_parser(name)
        s.add_argument('--experiment-root',required=True,help='RS v2 outputs/<experiment_name> folder')
        if name in ('plan','run','bind'):
            s.add_argument('--modes',nargs='+',help='Filter by RS experiment profile (or run_id)')
            s.add_argument('--seeds',nargs='+',help='Filter seeds')
            s.add_argument('--k',default='final',help='final | all | 0 | 2 | 4 | 8 ...')
        if name=='prepare':
            s.add_argument('--method',choices=['symlink','hardlink','copy'],default='symlink')
            s.add_argument('--execute',action='store_true',help='Actually create combined training folders')
            s.add_argument('--force',action='store_true',help='Rebuild stale generated combined snapshots')
        if name=='run':
            s.add_argument('--config',required=True)
            s.add_argument('--execute',action='store_true',help='Actually invoke SubspaceAD')
            s.add_argument('--limit',type=int,default=0)
            s.add_argument('--rerun',action='store_true')
            s.add_argument('--continue-on-error',action='store_true')
        if name=='bind':
            x=s.add_mutually_exclusive_group(required=True)
            x.add_argument('--results-root',help='Folders named by mode under this root')
            x.add_argument('--mapping-csv',help='Explicit job_id,results_csv or mode,seed,k,results_csv mapping')
            s.add_argument('--execute',action='store_true',help='Actually bind existing CSVs')
            s.add_argument('--replace',action='store_true',help='Replace previous result binding')
        if name=='analyze':
            s.add_argument('--selector-root',required=True,help='Existing unchanged RepresentativeSelection_v2 folder')
            s.add_argument('--replace',action='store_true',help='Replace conflicting old per-class results paths')
            s.add_argument('--heatmap-k',type=int,default=None)
            s.add_argument('--skip-v2',action='store_true',help='Only aggregate macro/micro; do not modify or invoke RS v2 analyzer')
        if name=='montage':
            s.add_argument('--k',type=int,required=True)
            s.add_argument('--classes',nargs='+')
            s.add_argument('--modes',nargs='+')
    return p.parse_args(argv)


def main(argv=None):
    args=parse_args(argv)
    root=Path(args.experiment_root).expanduser().resolve()
    if args.action=='prepare':
        rows=prepare(root,method=args.method,execute=args.execute,force=args.force)
        from collections import Counter
        print('Combined jobs:',len(rows),'Statuses:',dict(Counter(x['status'] for x in rows)))
        for r in rows:
            if r['status']=='incomplete':print('  INCOMPLETE',r['mode'],'K',r['k'],'missing:',r['missing_classes'])
        if args.execute:
            print('Wrote:',root/'combined_jobs.csv')
        else:
            print('PREVIEW ONLY; use prepare --execute to create snapshot folders and combined_jobs.csv')
        return 0
    if args.action=='plan':
        _,rows,_=current_job_manifest(root)
        filtered=choose_jobs(rows,args.modes,args.seeds,args.k)
        actual=[r for r in filtered if not r.get('baseline_reuse_of')]
        for x in actual:
            print(x['mode'],'seed',x['seed'],'K',x['k'],x['job_id'],
                  'DONE' if x['results_csv'] else 'PENDING')
        print('Multi-class SubspaceAD invocations:',len(actual),'(K00 shared once per seed)')
        return 0
    if args.action=='run':
        return run_batch(root,args.config,modes=args.modes,seeds=args.seeds,k=args.k,
                         execute=args.execute,limit=args.limit,rerun=args.rerun,
                         continue_on_error=args.continue_on_error)
    if args.action=='bind':
        n=bind_existing(root,mapping_csv=args.mapping_csv,results_root=args.results_root,
                        modes=args.modes,seeds=args.seeds,k=args.k,
                        execute=args.execute,replace=args.replace)
        print('Mapping count:',n,'(write' if args.execute else 'preview',')')
        return 0
    if args.action=='analyze':
        from rs_tools.report import summarize,create_plots
        # Summary analysis is safe and independent. Optional sync reuses preexisting RS v2 plotting.
        perclass,summary=summarize(root)
        n=create_plots(root,perclass,summary,heatmap_k=args.heatmap_k)
        print('Multiclass report:',root/'multiclass_reports','figures:',n)
        if not args.skip_v2:
            changes=sync_v2(root,replace=args.replace)
            print('Updated RS v2 downstream_jobs.csv paths:',changes)
            invoke_v2_analyzer(root,args.selector_root)
            print('Existing RS v2 per-class plots:',root/'reports')
        return 0
    if args.action=='montage':
        from rs_tools.report import selected_montage
        n=selected_montage(root,args.k,args.classes,args.modes)
        print('Selected-image montages:',n,root/'multiclass_reports'/'selected_montages')
        return 0
    raise RuntimeError('Unknown action')


if __name__=='__main__':
    try:sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted; completed results retained',file=sys.stderr)
        sys.exit(130)
    except (OSError,ValueError,RuntimeError,ImportError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        sys.exit(2)
