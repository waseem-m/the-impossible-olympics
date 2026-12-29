"""End-of-study time and authorization transitions on isolated metadata only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from . import barriers, forecast, follow, graph, observe, view
from .test_isolation import fixture, write


class Closeout(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.now=t=follow.cut(29,19)
        self.c,_,_=fixture(self.root,t)
        self.s,self.rows=observe.read_inputs(self.root,{},t)
        self.s['route']=()
        self.s['blocks']=dict.fromkeys(graph.STUDIES,0)

    def history(self):
        # The four anchor jobs account for 1100 catalogue seconds by t=100.
        done={f'anchor/{p}':99 for p in ('Living',*graph.PARENTS)}
        def reading(t,pub,cat,package=0):
            return dict(at=t,grant=dict(corrected=1),worker_seconds=dict(
                publish=pub,catalogue=cat,report=2000,**{'report-end':package}))
        rows=[reading(0,0,0),reading(100,0,1100),reading(200,260,1106),
              reading(400,450,1111),reading(900,900,1119),reading(1000,955,1119)]
        for st,at in zip(graph.STUDIES,(190,390,890)):
            done['publication/'+st]=at
            done['catalogue/'+st]=at+6
        self.s.update(done=done,now=1010)
        return rows

    def test_anchor_costs_excluded_elapsed_applied_once(self):
        rows=self.history()
        s=self.s
        costs=s['barriers']=barriers.closeout(s,rows)
        pub=costs['publication/III']
        cat=costs['catalogue/III']
        self.assertEqual([v['seconds'] for v in pub['observations']],[260,190,450])
        self.assertEqual([v['seconds'] for v in cat['observations']],[6,5,8])
        self.assertEqual((pub['elapsed'],cat['elapsed']),(65,0))
        jobs={j.key:j.seconds for j in graph.build(s,())}
        self.assertAlmostEqual(jobs['publication/III'],pub['seconds']-65)
        self.assertEqual(jobs['catalogue/III'],7)
        self.assertEqual(jobs['anchor/Fast'],0)
        later=deepcopy(rows[-1])
        later.update(at=1100)
        later['worker_seconds'].update(publish=1050,catalogue=1123)
        s['done']['publication/III']=1094
        s['now']=1101
        new=barriers.closeout(s,rows+[later])
        self.assertNotIn('publication/III',new)
        self.assertEqual(new['catalogue/III']['elapsed'],5)
        self.assertEqual(new['review/package']['elapsed'],0)

    def test_package_scales_with_workload_and_has_wide_bounds(self):
        rows=self.history()
        s=self.s
        p=barriers.closeout(s,rows)['review/package']
        self.assertGreater(p['seconds'],900)
        self.assertEqual(p['seconds'],p['summaries']+p['curves'])
        self.assertLess(p['low'],p['seconds'])
        self.assertGreater(p['high'],p['seconds']*1.25)
        rows[-1]['workload']={'III':dict(sealed=True,blocks=750)}
        self.assertGreater(barriers.closeout(s,rows)['review/package']['seconds'],p['seconds'])
        s['done'].update({'publication/III':980,'catalogue/III':990})
        rows[-1]['worker_seconds'].update(catalogue=1124,**{'report-end':123})
        s['barriers']=barriers.closeout(s,rows)
        p=s['barriers']['review/package']
        self.assertEqual(p['elapsed'],133)
        self.assertEqual(p['summaries'],955)
        self.assertEqual(next(j.seconds for j in graph.build(s,()) if j.key=='review/package'),p['seconds']-133)
        s['now']=1600
        self.assertEqual(barriers.closeout(s,rows)['review/package']['elapsed'],123)
        s['done']['review/package']=1500
        self.assertFalse(barriers.closeout(s,rows))

    def test_counter_reset_and_missing_anchors_isolate_bad_intervals(self):
        rows=self.history()
        del self.s['done']['anchor/Living']
        rows[-1]['worker_seconds']['publish']=50
        costs=barriers.closeout(self.s,rows)
        self.assertEqual(costs['publication/III']['elapsed'],0)
        self.assertTrue(costs['review/package']['retained'])
        self.assertEqual([v['seconds'] for v in costs['catalogue/III']['observations']],[5,8])

    def test_new_package_price_is_not_elapsed_or_progress(self):
        s=self.s
        s.update(slots=21)
        def finish():
            return s['now']+graph.run(graph.build(s,()),21)[0]['review/package']
        before=dict(at=s['now'],stages=[dict(eta=finish(),state='projected')],
                    controls={key:s[key] for key in forecast.CONTROLS})
        s['now']+=300
        s['barriers']={'review/package':dict(seconds=1600,elapsed=0)}
        changes=forecast.attribute(s,before,finish())
        self.assertAlmostEqual(changes['Elapsed time'],300)
        self.assertAlmostEqual(changes['Workload progress'],0)
        self.assertAlmostEqual(changes['Revised sealing and verification durations'],1180)

    def acknowledged(self,age):
        self.s['done']['review/package']=self.now-age
        self.s['snap']['phase']='mandatory studies verified'
        self.s['snap']['expected']['all']=self.s['snap']['slower']['all']=self.now-age+1
        self.s['accepted']={}
        self.s['grant']['corrected']=0
        self.s['after'].update(count=36288,scored_at=self.now-900)

    def report(self):
        row=forecast.report(self.s,self.rows,[],{'chosen':'previous'})
        return row,{stage['name']:stage for stage in row['stages']}

    def test_grace_then_local_wait_then_remote_retry_independent(self):
        self.acknowledged(193)
        row,stages=self.report()
        self.assertEqual(row['release']['state'],'pending')
        self.assertGreaterEqual(stages['Panel drainage']['eta'],self.now)
        self.acknowledged(300)
        row,stages=self.report()
        self.assertEqual(row['release']['state'],'delayed')
        for key in ['Panel drainage',follow.PANEL,follow.DIAG,follow.PUBLISH]:
            self.assertIsNone(stages[key]['eta'])
        self.assertEqual(stages[follow.PACKAGE]['state'],'complete')
        self.assertEqual(stages['Panel scoring']['state'],'complete')
        self.s['authority']=True
        self.s['failure']=dict(attempts=3,at=self.now)
        row,stages=self.report()
        self.assertEqual(row['release']['state'],'observed')
        self.assertIsNone(stages[follow.PUBLISH]['eta'])
        self.assertIsNotNone(stages[follow.DIAG]['eta'])
        self.s.update(authority=False,posted=self.now-2)
        _,stages=self.report()
        self.assertEqual(stages[follow.PUBLISH]['state'],'complete')
        self.assertIsNone(stages['Panel drainage']['eta'])

    def test_guard_hold_never_grants_grace_or_converts_receipts(self):
        self.acknowledged(30)
        self.s['intent']=False
        row,stages=self.report()
        self.assertEqual(row['release']['state'],'blocked')
        self.assertIsNone(stages[follow.DIAG]['eta'])
        self.s.update(intent=True,authority=True)
        self.s['gates']['failure']='delivery withdrawn'
        row,stages=self.report()
        self.assertIsNone(stages[follow.PUBLISH]['eta'])
        self.assertEqual(row['release']['state'],'blocked')
        self.assertEqual(stages[follow.PACKAGE]['state'],'complete')

    def test_pending_receipt_and_release_identity(self):
        now=self.now
        intent=dict(build='a'*64,head='b'*40,branch='b')
        write(self.c/'r41/publication-intent.json',intent)
        from hashlib import sha256
        marker=self.c/'receipts'/(sha256(b'review/package').hexdigest()+'.json')
        write(marker,{})
        import os
        os.utime(marker,(now-60,now-60))
        for build,state in [(None,'pending'),('wrong','blocked'),('a'*64,'observed')]:
            if build:
                write(self.c/'release-authority.json',dict(intent,build=build,proof='d'*64))
            if build=='a'*64:
                snap=observe.load(self.c/'status.json')
                snap['expected']['all']=snap['slower']['all']=now-58
                write(self.c/'status.json',snap)
            self.s,self.rows=observe.read_inputs(self.root,{},now)
            self.s['grant']['corrected']=0
            row,stages=self.report()
            self.assertEqual(row['release']['state'],state)
            self.assertEqual(stages[follow.PACKAGE]['state']=='complete',build=='a'*64)
            if not build:
                self.assertNotIn('actual',stages[follow.PACKAGE])
            self.assertIn('Local release authorization',view.markdown(row,{}))
            json.dumps(row,allow_nan=False)
