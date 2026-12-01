import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT=Path(__file__).resolve().parents[1]/'batch_subspacead.py'
MODES=['random_only','coverage_only','residual_only','random_residual','coverage_residual','random_gate','coverage_gate']


def write_csv(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class BatchToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.exp=self.root/'experiment'
        self.exp.mkdir()
        self.records=[]
        for i, mode in enumerate(MODES):
            for k in (0,2,4,6,8):
                j=f'{mode}_seed42_{i}__class1__K{k:03d}'
                snap=self.exp/'snapshots'/mode/f'K{k:03d}'
                directory=snap/'class1'/'train'/'good'
                directory.mkdir(parents=True)
                (directory/'im.jpg').write_bytes(b'fake')
                self.records.append(dict(job_id=j,run_id=f'{mode}_seed42_{i}',mode=mode,selection_mode=mode,
                                         seed='42',class_name='class1',k=str(k),training_root=str(snap),
                                         baseline_reuse_of=(self.records[0]['job_id'] if k==0 and i else ''),
                                         results_csv='',status='pending_external_run'))
        self.manifest=self.exp/'downstream_jobs.csv'
        write_csv(self.manifest,self.records,list(self.records[0]))
        self.fake=self.root/'FakeSubspaceAD'
        self.fake.mkdir()
        (self.fake/'main.py').write_text('''
import argparse
from pathlib import Path
import csv
p=argparse.ArgumentParser()
p.add_argument('--dataset_name')
p.add_argument('--train_root')
p.add_argument('--val_root')
p.add_argument('--test_root')
p.add_argument('--categories')
p.add_argument('--seed')
p.add_argument('--outdir')
args,other=p.parse_known_args()
out=Path(args.outdir)/'nested_run'
out.mkdir(parents=True,exist_ok=True)
with (out/'category_results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['category','TP','TN','FP','FN','Image_AUROC','pca_dim','threshold'])
 w.writeheader();w.writerow({'category':args.categories,'TP':9,'TN':8,'FP':2,'FN':1,'Image_AUROC':0.8,'pca_dim':600,'threshold':10})
print('FAKE MODEL COMPLETED')
''',encoding='utf-8')
        val=self.root/'val';test=self.root/'test';val.mkdir();test.mkdir()
        self.cfg=self.root/'config.json'
        self.cfg.write_text(json.dumps({'subspacead_dir':str(self.fake),'python_bin':sys.executable,
            'val_root':str(val),'test_root':str(test),'static_args':[]}),encoding='utf-8')

    def call(self,*args,check=True):
        return subprocess.run([sys.executable,str(SCRIPT),*args,'--experiment-root',str(self.exp)],
                              capture_output=True,text=True,check=check)

    def test_plan_final_seven_and_all_29(self):
        p=self.call('plan')
        self.assertIn('7 個實際三篩工作',p.stdout)
        p=self.call('plan','--all-k')
        self.assertIn('29 個實際三篩工作',p.stdout)

    def test_run_no_execute_does_not_modify(self):
        p=self.call('run','--config',str(self.cfg),'--limit','2')
        self.assertIn('--execute',p.stdout)
        self.assertFalse(any(r['results_csv'] for r in self.records))
        self.assertFalse((self.exp/'subspacead_results').exists())

    def test_run_two_and_resume(self):
        p=self.call('run','--config',str(self.cfg),'--limit','2','--execute','--no-analyze')
        self.assertIn('OK category_results.csv',p.stdout)
        with self.manifest.open(newline='') as f:
            data=list(csv.DictReader(f))
        done=[r for r in data if r['results_csv']]
        self.assertEqual(len(done),2)
        for r in done:
            self.assertTrue(Path(r['results_csv']).exists())
        p=self.call('run','--config',str(self.cfg),'--limit','2','--execute','--no-analyze')
        self.assertIn('SKIP 已有結果',p.stdout)

    def test_bind_existing_seven_named_dirs(self):
        root=self.root/'manual_results'
        for m in MODES:
            d=root/m/'run_x';d.mkdir(parents=True)
            write_csv(d/'category_results.csv',[{'category':'class1','TP':9,'TN':8,'FP':2,'FN':1}],
                      ['category','TP','TN','FP','FN'])
        p=self.call('bind','--results-root',str(root),'--k','8','--execute','--no-analyze')
        self.assertIn('已綁定 7 組結果',p.stdout)
        with self.manifest.open(newline='') as f:
            data=list(csv.DictReader(f))
        bound=[r for r in data if r['results_csv']]
        self.assertEqual(len(bound),7)
        self.assertTrue(all(r['k']=='8' for r in bound))

    def test_bind_mismatched_category_rejected_without_edit(self):
        root=self.root/'wrong';root.mkdir()
        for m in MODES:
            d=root/m;d.mkdir()
            write_csv(d/'category_results.csv',[{'category':'class2','TP':9,'TN':8,'FP':2,'FN':1}],
                      ['category','TP','TN','FP','FN'])
        p=self.call('bind','--results-root',str(root),'--k','8','--execute','--no-analyze',check=False)
        self.assertNotEqual(p.returncode,0)
        with self.manifest.open(newline='') as f:
            self.assertFalse(any(r['results_csv'] for r in csv.DictReader(f)))

    def test_explicit_mapping_file(self):
        data=self.records[4] # first profile K8
        root=self.root/'arbitrary_folder';root.mkdir()
        write_csv(root/'category_results.csv',[{'category':'class1','TP':5,'TN':7,'FP':3,'FN':5}],
                  ['category','TP','TN','FP','FN'])
        path=self.root/'map.csv'
        write_csv(path,[{'job_id':data['job_id'],'results_csv':str(root)}],['job_id','results_csv'])
        p=self.call('bind','--mapping-csv',str(path),'--k','8','--execute','--no-analyze')
        self.assertIn('已綁定 1 組結果',p.stdout)


if __name__=='__main__':unittest.main()
