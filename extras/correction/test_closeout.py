"""Only synthetic data. No network, production boards or independent races."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from . import closeout as rc, contracts as c, evidence, analysis41 as a
from .provenance import checksum
from .ledger import atomic,keyfile

class Review(TestCase):
    def test_bounds(self):
        for v in ['/home/'+'example','/mnt/'+'data','file://test']:
            with self.assertRaises(ValueError):rc.validate(v)
    def test_reject_unreviewed_head(self):
        with patch.object(rc,'git',return_value='main') as command:
            with self.assertRaises(ValueError):rc.post({'head':'x'*40})
            self.assertEqual(command.call_count,1)
    def test_both_baselines(self):
        rows=[dict(career='P',age=t,rate=r/48,historical_rate=r/48,seed=seed,split='dev',
                   parent_rate=35/48,historical_parent_rate=12/48,tier='hard',metres=48)
              for t,r in [(1,21),(2,8)] for seed in c.SEEDS]
        agg,individual=a.stability(rows)
        for item in individual+agg:
            self.assertAlmostEqual(item['trained_loss'],13/48)
            self.assertAlmostEqual(item['including_parent_loss'],(27 if item['source']=='rate' else 13)/48)
    def test_four_way_support(self):
        rows={k:dict(parent='Fast',width=128,seed=k,distance=48,tier='hard',races=144,
                 joint=n,speed=(.1 if n>=20 else None),completion=.1,
                 completion_ci=[0,.2],speed_ci=([0,.2] if n>=20 else None))
                 for k,n in zip(c.SEEDS,(19,40,20))}
        raw,avg=a.summarize_effects(rows)
        self.assertEqual(avg[0]['speed_seeds'],2)
        self.assertIsNone(avg[0]['speed'])
        self.assertEqual(raw[0]['joint'],19)
        with self.assertRaises(ValueError):evidence.check_effects('II',rows)
    def test_empty_proof(self):
        with self.assertRaises(ValueError):rc.check_files(dict(tasks={},proof={}))
    @patch('correction.native_proof.verify_release')
    def test_bound_assets(self, native_check):
        with TemporaryDirectory() as tmp,patch.object(rc,'OUT',Path(tmp)),patch.object(rc,'REPORT',Path(tmp)),patch.object(rc,'LOCAL',Path(tmp)):
            root=Path(tmp)
            def rows(name,cols,cases):
                with (root/name).open('w') as f:
                    w=csv.DictWriter(f,fieldnames=cols.split());w.writeheader();w.writerows(cases)
            def bind(path,data):
                atomic(path,data);return checksum(path)
            def stub(name):
                p=root/name
                p.write_text('fixture')
            for n in ['index.html','demonstration.html','paired-timing.json','timing.html','historical-audit.json','original-III-eligibility.json']:stub(n)
            grid=sorted(rc.cells())
            jobs={f'fit/{g}/{s}/{a}':dict(actor='a'*64) for g,s,a,*_ in grid}
            receipt={i:bind(keyfile(root/'receipts',i,'.json'),dict(task=i)) for i in
                   (*jobs,*('complete/'+s for s in c.STUDIES),*('publication/'+s for s in c.STUDIES))}
            proof={f:bind(root/f,dict(item=f)) for s in c.STUDIES for f in rc.required_proofs(s)}
            fields='stage career seed age actor interval_seconds split metres tier n finishes rate speed progress parent_rate parent_paired_speed parent_joint historical_sha historical_rate historical_speed paired_change joint gains losses historical_parent_rate parent_actor historical_parent failed_before_first failures failure_bins'
            rows('trajectory.csv',fields,
                 (dict(career=g,seed=s,age=age,split=t,metres=n,tier=u,n=24,rate=.5,finishes=12,speed=3.75,actor='a'*64)
                  for g,s,age,t,n,u in grid))
            for f in ['stability.csv','stability-seeds.csv']:
                rows(f,'career panel metres tier source seed first last points parent_rate trained_loss including_parent_loss peak_age peak_including_parent_age normalized_auc trained_auc drawdown final_four_sd recovered_from_minimum half_to_end_change final_rate mean_of_seed_losses mean_of_seed_losses_including_parent mean_rate peak_of_mean_age',[dict(career='example')])
            for name in c.STUDIES:
                stub(name+'-pairs.csv')
                rows(name+'-selection.csv','career metres passed registered qualified ordinary qualified_ordinary hard qualified_hard',
                     [dict(career='example',metres=n) for n in (24,48)])
                rows(name+'-confirmation.csv','id metres tier n rate finishes speed progress actor component frontier allowed',
                     [dict(id='example',metres=n,tier=t,n=z,rate=.5,finishes=z//2)
                      for n in (24,48) for t,z in [('hard',144),('nominal',96),('ordinary',288)]])
                if name in ('II','III'):
                    m=72 if name=='II' else 162
                    rows(name+'-interactions.csv','parent width reference metres tier seed races completion completion_lo completion_hi joint speed speed_lo speed_hi',[{}]*m)
                    rows(name+'-interaction-means.csv','parent width reference metres tier completion completion_seeds speed speed_seeds joint_min joint_max',[{}]*(m//3))
                atomic(root/(name+'-finding.json'),dict(n=1,ineligible=[],champions=[],primary='X',size=1,deployed='Living',validation_nominee='Living',confirmation_retention={},recommendation='Retain Living.',
                      interactions_sha=proof.get('studies/'+name+'/interactions.json'),
                      means=dict(fixed={'1':dict(finish=dict(mean=.1),hard=dict(mean=.2),paired_speed=dict(mean=None))}),
                      principal={'1':dict(hard_warning=True,ordinary=dict(joint=0,finish_change=-.2))}))
            atomic(root/'verification.json',dict(tasks=receipt,proof=proof,checkpoints=jobs,outputs=rc.output_hashes(root),
                 build=bind(root/'r41/active.json',{}),lineage=bind(root/'lineage.json',{})))
            self.assertIn('II-interactions.csv',rc.package())
            native_check.assert_called_once_with(receipt)
            for file,old,new in [('trajectory.csv','a'*64,'b'*64),('trajectory.csv','3.75','5.75'),
                                 ('III-confirmation.csv','example','swapped'),('II-interactions.csv','joint','fake')]:
                p=root/file
                raw=p.read_bytes()
                changed=raw.replace(old.encode(),new.encode(),1)
                self.assertNotEqual(raw,changed)
                p.write_bytes(changed)
                with self.assertRaises(ValueError):rc.package()
                p.write_bytes(raw)
