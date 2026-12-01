#!/usr/bin/env python3
"""Rebuild combined multi-class training sets from an EXISTING v2 experiment.
No model/selection work is performed; safe to use after a completed v2 run.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rs_tools.combine import prepare


def main():
    p=argparse.ArgumentParser(description='Combine same-mode/seed/K class snapshots into one MVTec train root')
    p.add_argument('--experiment-root',required=True)
    p.add_argument('--method',choices=['symlink','hardlink','copy'],default='symlink')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--force',action='store_true',help='Replace stale generated training roots ONLY after validating downstream results')
    a=p.parse_args()
    rows=prepare(a.experiment_root,method=a.method,execute=not a.dry_run,force=a.force)
    print('Combined entries:',len(rows),'statuses:',dict(Counter(x['status'] for x in rows)))
    for r in rows:
        if r['status']=='incomplete':
            print('INCOMPLETE:',r['mode'],'seed=',r['seed'],'K=',r['k'],'missing=',r['missing_classes'])
    if not a.dry_run:
        print('Jobs:',Path(a.experiment_root).resolve()/'combined_jobs.csv')

if __name__=='__main__':main()
