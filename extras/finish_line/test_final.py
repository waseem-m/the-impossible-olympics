from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from fixed_race import report
from .data import spacing,panel
from .lease import Lease, LIMIT
from .practice import terminal,course
from .selection import flags,dominates,match,delta
from .screen import effects


class Checks(unittest.TestCase):
    def test_lease_and_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Lease(tmp)
            a.finished.touch()
            a.begin()
            with self.assertRaises(RuntimeError):
                Lease(tmp).begin()
            with patch.object(a,'workers',side_effect=[LIMIT-9,LIMIT-10]):
                with patch('time.sleep') as nap:
                    a.claim(10)
                    nap.assert_called_once()
            self.assertEqual(a.demand(),10)
            a.release(post_stop=True)
            self.assertFalse(a.finished.exists())
            with patch('finish_line.lease.generation',return_value=None):
                Lease(tmp).release(post_stop=True)
            self.assertTrue(a.finished.exists())
            self.assertEqual(a.demand(),0)
            a.begin()
            a.claim(6)
            self.assertEqual(a.demand(),6)
            a.release()

    def test_decision(self):
        for spaced,longer,arms in [(False,True,['A','B']),(True,False,['B','C']),
                                   (True,True,['A','B','C']),(False,False,[])]:
            def fake(out,i,b,n):
                return [dict(key=j,offsets=list(u['offsets']),finish=(i!='Fast' or
                        not ((spaced and u['offsets'][0]!=0) or (longer and n==2))))
                        for j in range(24) for u in spacing(b,n,j)]
            with patch('finish_line.screen.gaps',fake):
                self.assertEqual(effects(None,1)['arms'],arms)
                self.assertEqual(effects(None,2)['arms'],arms or ['A','B'])

    def test_races(self):
        ids=set()
        for stage in ('dev','validation','test0','test1','test2'):
            keys={q['key'] for q in panel(stage,1)}
            self.assertFalse(ids&keys)
            ids|=keys
            self.assertEqual(len(keys),72 if stage=='dev' else 176)
        self.assertEqual(len({q['variant'] for b in range(2) for i in range(24)
                             for n in [1,2] for q in spacing(b,n,i)}),960)
        for n in [1,2]:
            self.assertEqual(terminal(False,3*n,3*n,None,12*n,.1),1)
            self.assertEqual(terminal(True,3*n,3*n,12*n,12*n,.1),2)
            self.assertGreater(terminal(True,3*n,3*n,8*n,12*n,.25),
                               terminal(True,3*n,3*n,8*n,12*n,.1))
            self.assertEqual(course(42,'ordinary',n,True),course(42,'ordinary',n,False))

    def test_advance(self):
        self.assertTrue(dominates((.88,3.5),(.88,3.3)))
        self.assertFalse(dominates((.88,3.5),(.92,3.3)))
        def hist(v,s):
            return [[dict(joint=20,f=v,hard=v,rate=.6+v,pace=3.,speed=s)]*2]*3
        old=[hist(.1,0.),hist(0.,0.)]
        self.assertTrue(flags(hist(-.1,-.01),old,False)['reverse'])
        self.assertTrue(flags(hist(.1,-.04),old,False)['speed'])
        self.assertTrue(flags(hist(.1,.001),old,False)['speed'])
        self.assertFalse(flags(hist(.1,.05),old,False)['speed'])

    def test_practical(self):
        row=dict(finish=True,time=8.,distance=24,key=1,tier='ordinary',physics=1,start=2,layout=[])
        for count in (19,20):
            a=[dict(row,key=i) for i in range(count)]
            b=[dict(x,time=9.) for x in a]
            self.assertEqual(report.paired(a,b)['practical_pair'],count>=20)
            self.assertGreater(delta(a,b)['speed'],.1)
            with self.assertRaises(AssertionError):
                match(a,list(reversed(b)))
