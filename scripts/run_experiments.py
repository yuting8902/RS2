#!/usr/bin/env python3
"""Run RepresentativeSelection modes only. SubspaceAD_ runs separately."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import argparse
import logging
from repselect.runner.experiment_runner import run_experiments
from repselect.evaluation.reports import generate_reports


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--paths',default=str(ROOT/'configs/paths.yaml'))
    p.add_argument('--config',default=str(ROOT/'configs/selection.yaml'))
    p.add_argument('--experiments',default=str(ROOT/'configs/experiments.yaml'))
    p.add_argument('--classes',nargs='+')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--no-resume',action='store_true')
    p.add_argument('--no-combined',action='store_true',help='Skip combined multi-class snapshots')
    args=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    output=run_experiments(args.paths,args.config,args.experiments,
          classes=args.classes,dry_run=args.dry_run,no_resume=args.no_resume,no_combined=args.no_combined)
    if not args.dry_run:
        generate_reports(output)
        print('Experiment outputs:',output)
        if (output/'combined_jobs.csv').is_file():
            print('Multi-class train roots and downstream jobs:',output/'combined_jobs.csv')
        print('NEXT: run SubspaceAD_ separately; fill downstream_jobs.csv results_csv fields;')
        print(f'      python scripts/analyze_results.py --experiment-root "{output}"')

if __name__=='__main__':
    main()
