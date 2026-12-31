"""Small fixtures exercise decision logic without querying any evaluation bank."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tier1.common import read,save
from .data import panel,receipt,identity,SEEDS,MID,CORE
from .selection import shortlist,stats,nominees,flags
from .research import define,schedule_followups,member,run_block
from .confirm import holm,confirm,STAGES


class TestDecision(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)
        self.arms=[define('Fast',a) for a in 'BC']
        self.students=[member(g,s,MID) for g in self.arms for s in SEEDS]
        self.names=[*CORE,'Mix1','Mix2','Mix3',*self.students]
        self.records={i:dict(name=i,checksum=i,schema='test',view='',recipe={},group='demo')
                      for i in self.names}
        for g in self.arms:
            for s in SEEDS:
                self.records[member(g,s,MID)].update(experiment=g['id'],base_id='Fast',arm=g['arm'],seed=s)

    def fixture(self,stage,names):
        for i in names:
            for n in (1,2):
                result=[]
                for j,q in enumerate(panel(stage,n)):
                    success=j%4!=1 or i==self.students[0]
                    result.append(dict(q,finish=success,physics=1,start=1,layout=[],distance=24*n,
                        time=5*n if i==self.students[0] else 7*n,metres=23*n,
                        failure=None if success else 'fall'))
                save(receipt(self.out,stage,n,i),dict(identity=identity(self.records[i]),rows=result))

    def test_followups_and_selection(self):
        self.fixture('dev',self.names)
        save(self.out/'route.json',dict(spacing=True))
        table=stats(self.out,'dev',self.names)
        self.assertIn(self.students[0],nominees(self.out,self.records,table))
        selection=shortlist(self.out,self.records,table,self.students)
        self.assertTrue(set(self.students)<=set(selection['names']))
        self.assertEqual(selection['primary'],self.students[0])
        decisions={g['id']:dict(rule=dict(speed=True,slow=True,gains=0,credit=True)) for g in self.arms}
        blocks=schedule_followups(self.out,self.records,self.arms,decisions,MID)
        self.assertEqual([g.get('bonus',.1) for g in blocks[0]],[.1,.25,.5])
        self.assertTrue(any(g.get('kl') for block in blocks for g in block))
        self.assertTrue(any(g.get('lam') for block in blocks for g in block))
        self.assertTrue(any(g['arm']=='D' for block in blocks for g in block))

    def test_new_champion_and_lock(self):
        names=['Living','Fast',self.students[0]]
        for stage in STAGES:
            self.fixture(stage,names)
        save(self.out/'protocol.json',{})
        class Stub:
            def batch(self,*args):
                return True
        selection=dict(names=names,historical=names[:2],primary=names[-1],methods=[])
        confirm(self.out,Stub(),self.records,selection)
        result=read(self.out/'verdict.json')
        self.assertTrue(result['claims'][names[-1]]['overall'])
        self.assertTrue(result['claims'][names[-1]]['parent_gain'])
        self.assertFalse(result['claims']['Fast']['overall'])
        self.assertEqual(result['principal']['1']['ordinary']['joint'],216)
        self.assertEqual(holm(dict(a=.04,b=.01)),dict(a=.04,b=.02))

    def test_restart_no_tuning(self):
        class Stub:
            def __init__(self,root):
                self.out=root
            def batch(self,*args):
                raise AssertionError('must not start an infeasible career')
        self.assertEqual(run_block(Stub(self.out),{}, {},'late',self.arms,1),([],{}))
        with self.assertRaises(AssertionError):
            stats(self.out,'test0',self.names)
