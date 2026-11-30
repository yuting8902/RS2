#!/usr/bin/env python3
"""Import external 3rd-stage CSV into experiment report, no SubspaceAD imports/calls."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import argparse
from repselect.evaluation.downstream import import_results
from repselect.evaluation.reports import generate_reports


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--experiment-root',required=True)
    p.add_argument('--manifest',default=None,help='CSV with results_csv filled in; default root/downstream_jobs.csv')
    args=p.parse_args()
    rows=import_results(args.experiment_root,args.manifest)
    status=generate_reports(args.experiment_root)
    print('Imported',sum(r['result_status']=='imported' for r in rows),'of',len(rows),'downstream jobs')
    print('Reports:',Path(args.experiment_root).resolve()/'reports')

if __name__=='__main__':main()
