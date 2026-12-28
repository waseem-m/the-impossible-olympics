"""Offline release checks. No network, experiment, archive or engine is needed."""
import csv, json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from . import closeout as rc,contracts as spec
from .provenance import checksum
from .ledger import atomic

class Review(TestCase):
    def test_bounds(self):
        for v in ['/home/'+'example','/mnt/'+'data','file://test']:
            with self.assertRaises(ValueError):rc.validate(v)
    def test_reject_unreviewed_head(self):
        with patch.object(rc,'git',return_value='main') as command:
            with self.assertRaises(ValueError):rc.post({'head':'x'*40})
            self.assertEqual(command.call_count,1)
    def test_summary_only(self):
        with TemporaryDirectory() as tmp,patch.object(rc,'OUT',Path(tmp)),patch.object(rc,'REPORT',Path(tmp)):
            root=Path(tmp)
            def rows(name,cols,cases):
                with (root/name).open('w') as f:
                    w=csv.DictWriter(f,fieldnames=cols.split());w.writeheader();w.writerows(cases)
            atomic(root/'lineage.json',{})
            atomic(root/'verification.json',dict(tasks={},proof={},lineage=checksum(root/'lineage.json')))
            rows('trajectory.csv',
                 'stage career seed age actor interval_seconds split metres tier n finishes rate speed progress parent_rate parent_paired_speed parent_joint historical_sha historical_rate historical_speed paired_change joint gains losses',
                 (dict(career=g,seed=s,age=a,split=t,metres=n,tier=u,n=24,rate=.5,finishes=12,actor='a'*64)
                  for stage in spec.STUDIES for g,s,ages in spec.branch(stage) for a in ages
                  for t in ('dev','validation') for n in (24,48) for u in ('ordinary','hard','nominal')))
            rows('stability.csv','career panel metres tier source first last points peak_of_mean_age peak_of_mean_loss mean_of_seed_losses mean_rate half_to_end_change',[dict(career='example')])
            for name in spec.STUDIES:
                rows(name+'-selection.csv','career metres passed registered qualified ordinary qualified_ordinary hard qualified_hard',
                     [dict(career='example',metres=n) for n in (24,48)])
                rows(name+'-confirmation.csv','id metres tier n rate finishes speed progress actor component frontier',
                     [dict(id='example',metres=n,tier=t,n=z,rate=.5,finishes=z//2)
                      for n in (24,48) for t,z in [('hard',144),('nominal',96),('ordinary',288)]])
                atomic(root/(name+'-finding.json'),dict(n=1,ineligible=[],champions=[],primary='X',size=1,
                      means=dict(fixed={'1':dict(finish=dict(mean=.1),hard=dict(mean=.2),paired_speed=dict(mean=None))}),
                      principal={'1':dict(hard_warning=True,ordinary=dict(joint=0,finish_change=-.2))}))
            self.assertEqual(len(rc.package()),11)
            (root/'lineage.json').write_text('{"changed":true}')
            with self.assertRaises(ValueError):rc.package()
