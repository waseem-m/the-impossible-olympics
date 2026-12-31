"""Small scheduler and evidence fixtures. No training or independent outcomes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import time

from finish_line import data
from tier1.common import save, read, sha
from . import campaign as c, confirmation as conf, design as d, dispatch as q, report


def block():
    time.sleep(900)


class MatrixTests(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)

    def test_grid_and_keys(self):
        self.assertEqual(len(set(d.ALL)),27)
        self.assertEqual(len(d.GRID)*len(d.ALL),405)
        self.assertEqual(set(d.NEW),set(d.ALL)-set(d.depth.RUNS))
        self.assertEqual(d.END*len(d.NEW),150994944)
        d.check_keys()
        for t in (*d.PANELS,*d.core.STAGES):
            rows=d.cases(t,1)
            self.assertEqual(tuple(sum(x['tier']==k for x in rows) for k in data.TIERS),
                             d.COUNTS.get(t,d.COUNTS['validation']))
            self.assertEqual(data.layout(rows[10]),data.layout(d.cases(t,2)[10])[:3])

    def packet(self,age):
        p=self.out/'state-rolling-0.pt'
        p.write_text(str(age))
        save(p.with_suffix('.json'),dict(age=age,sha=sha(p)),replace=True)
        save(self.out/'progress.json',dict(age=age),replace=True)

    def test_three_hour_job(self):
        w=q.Watch(0,0)
        for i in range(1,125):
            self.packet(i*4096)
            self.assertEqual(w.check(i*90,self.out,d.END),0)
        self.assertGreater(w.last,10800)

    def test_progress_not_timestamps(self):
        w=q.Watch(0,0)
        self.packet(4096)
        w.check(90,self.out,d.END)
        self.packet(4096)
        self.assertEqual(w.check(390,self.out,d.END),1)
        self.packet(8192)
        (self.out/'state-rolling-0.pt').write_bytes(b'truncated')
        self.assertEqual(w.check(690,self.out,d.END),2)
        (self.out/'progress.json').write_text('{')
        self.assertEqual(w.check(990,self.out,d.END),3)
        self.assertEqual(w.age,4096)
        self.packet(8192)
        self.assertEqual(w.check(1000,self.out,d.END),0)
        self.assertEqual(w.level,0)
        self.assertEqual(w.check(4000,self.out,d.END,True),0)
        self.assertEqual(w.check(4250,self.out,d.END),0)

    def test_independent_timeout_and_resume(self):
        b=q.Batch(self.out,Mock(),'training',self.out)
        self.packet(4096)
        a=q.Task(self.out/'done',block,(),'training',8192)
        other=q.Task(self.out/'another',block,())
        b.add(a)
        b.add(other)
        try:
            b.launch(a)
            b.launch(other)
            b.active[a.marker][1].last-=1000
            b.collect(True)
            self.assertNotIn(a.marker,b.active)
            self.assertTrue(b.active[other.marker][0].is_alive())
            self.assertTrue((b.errors(a)/'1.json').exists())
            b.launch(a)
            self.assertEqual(b.active[a.marker][-1],4096)
        finally:
            for proc,*_ in b.active.values():
                q.stop(proc)

    def test_marker_recovery_and_quarantine(self):
        b=q.Batch(self.out,Mock(),'training',self.out)
        a=q.Task(self.out/'done',block,())
        b.errors(a).mkdir(parents=True)
        save(b.errors(a)/'3.json',{})
        b.add(a)
        self.assertIn(a.marker,b.failed)
        a.marker.touch()
        again=q.Batch(self.out,Mock(),'training',self.out)
        again.add(a)
        self.assertEqual(again.done,{a.marker})
        self.assertFalse(again.failed)

    def test_forced_release_and_shared_limit(self):
        g=q.Gate(self.out)
        g.finished.touch()
        complete=self.out/'complete.json'
        with patch.object(c,'II',self.out):
            self.assertFalse(c.ready(g))
            complete.touch()
            self.assertTrue(c.ready(g))
            g.begin()
            self.assertFalse(c.ready(g))
        with patch.object(q,'LIMIT',21),patch.object(g,'workers',return_value=15):
            self.assertEqual(g.available(21),6)
            self.assertEqual(g.demand(),21)
            self.assertEqual(g.available(6),6)
            self.assertEqual(g.demand(),6)
            self.assertEqual(q.demand(6,0,25*q.GIB,True),6)
            self.assertEqual(q.demand(6,50,30*q.GIB,True),21)
            self.assertEqual(q.demand(6,0,23*q.GIB,True),21)
            self.assertEqual(q.demand(6,10,30*q.GIB,False),6)
        g.release(post_stop=True)
        self.assertFalse(g.finished.exists())
        with patch('finish_line.lease.generation',return_value=None):
            g.release(post_stop=True)
        self.assertTrue(g.finished.exists())
        self.assertEqual(g.demand(),0)

    def test_wait_for_coordinator_release(self):
        g=q.Gate(self.out)
        g.finished.touch()
        (self.out/'depth-owner.json').touch()
        (self.out/'complete.json').touch()
        with patch.object(c,'II',self.out):
            self.assertFalse(c.ready(g))

    def test_no_barrier_and_full_graph(self):
        b=q.Batch(self.out,Mock(),'training',self.out)
        refresh=c.training_graph(self.out)
        refresh(b)
        self.assertEqual(len(b.jobs),6)
        first=next(iter(b.jobs))
        b.done.add(first)
        refresh(b)
        self.assertEqual(len(b.jobs),12)
        self.assertEqual(sum(j.kind=='training' for j in b.jobs.values()),7)
        for _ in range(75):
            b.done.update(b.jobs)
            refresh(b)
        for kind,count in [('training',90),('dev',180),('validation',180),('probe',90),
                           ('verify',15),('report',15)]:
            self.assertEqual(sum(j.kind==kind for j in b.jobs.values()),count)

    def test_selection_no_scores(self):
        with patch.object(conf.selection,'stats',side_effect=lambda out,panel,ids: dict.fromkeys(ids)) as stats, \
             patch.object(conf.route,'quality',return_value=(True,1)):
            selection=conf.select(self.out)
        self.assertEqual(stats.call_args.args[1],'validation')
        self.assertEqual(len(selection['selected']),27)
        self.assertEqual(len(selection['nominees']),9)
        self.assertTrue(all(x.endswith('-393216') for x in selection['selected'].values()))
        for key in d.PRIMARY:
            pairs=selection['methods'][key]
            self.assertEqual(len(pairs),3)
            for row in pairs:
                self.assertIn('-w256-',row['treatment'])
                self.assertIn('-w128-',row['control'])

    def test_contamination(self):
        (self.out/'races/fresh1').mkdir(parents=True)
        with self.assertRaises(RuntimeError):
            conf.lock(self.out)

    def test_panel_mismatch_and_anchor(self):
        def fixture(out,stage,n,i,r):
            sizes={'dev':(36,24),'validation':(96,48)}
            totals={'dev':(98,40),'validation':(267,82)}
            seed=int(i.split('-')[2])-209101
            return [dict(tier=t,finish=seed*size+k<total)
                    for t,size,total in zip(('ordinary','hard'),sizes[stage],totals[stage])
                    for k in range(size)]
        with patch.object(report,'record'),patch.object(report,'verify_panel',side_effect=fixture):
            self.assertEqual(report.fixture(self.out)['dev'][0],(98,108))
        with patch.object(report,'record'),patch.object(report,'verify_panel',return_value=[]):
            self.assertRaises(ValueError,report.fixture,self.out)

    def test_reversal(self):
        seq=[dict(parent='Fast',width=256,seed=1,distance=24,tier='hard',panel='development',
                  age=d.HALF+4096*k,rate=r,parent_delta=r-.8)
             for k,r in enumerate([.7,.9,.5,.74])]
        report.previous.longitudinal(seq)
        row=report.summarize(seq)[0]
        self.assertAlmostEqual(row['loss'],.16)
        self.assertAlmostEqual(row['max_drawdown'],.4)
        self.assertAlmostEqual(row['late_recovery'],.24)
        self.assertLess(seq[-1]['parent_delta'],0)

    def test_broken_report_cannot_stop_training(self):
        with patch.object(report,'render',side_effect=ValueError('test')), \
             patch.object(c,'LOCAL',self.out),patch.object(c.traceback,'print_exc'):
            c.publish(self.out,1)
            self.assertFalse(read(self.out/'publication/1.json')['published'])

    def test_selection_lock_keeps_full_previous_field(self):
        past=self.out/'previous'
        snap=lambda out,run,age: dict(checksum=d.LABEL(run,age))
        chosen={f'{p}-{w}-{s}':d.LABEL((p,w,s),d.GRID[0]) for p,w,s in d.ALL}
        records={d.LABEL(r,a):snap(None,r,a) for r in d.depth.RUNS for a in (d.GRID[0],d.HALF,d.END)}
        records[d.depth.MIX_B]=dict(checksum='reference')
        save(past/'selection.json',dict(selected={k:v for k,v in chosen.items() if v in records}))
        save(past/'confirmation-lock.json',dict(records=records,selection=sha(past/'selection.json')))
        save(self.out/'extension.json',dict(roster=sha(past/'confirmation-lock.json')))
        save(self.out/'protocol.json',{})
        for a in d.GRID:
            save(self.out/'rungs'/f'{a}.json',{})
        with patch.object(conf,'II',past),patch.object(conf,'record',side_effect=snap), \
             patch.object(conf,'verify_age',return_value={}),patch.object(conf,'select',return_value=dict(selected=chosen)) as choose, \
             patch.object(data,'identity',side_effect=lambda r:r['checksum']):
            seal=conf.lock(self.out)
            self.assertEqual(len(seal['records']),len(records)+18)
            self.assertIn(d.depth.MIX_B,seal['references'])
            self.assertEqual(seal,conf.lock(self.out))
            choose.assert_called_once()
            save(self.out/'protocol.json',dict(changed=True),replace=True)
            self.assertRaises(AssertionError,conf.lock,self.out)

    def test_pending_marker_resume_skips_verified_jobs(self):
        b=q.Batch(self.out,Mock(),'training',self.out)
        for run in d.NEW:
            path=d.depth.path(self.out,run)
            save(path/f'cost-{d.GRID[0]}.json',{})
        c.training_graph(self.out)(b)
        self.assertEqual(len(b.done),6)
        self.assertEqual(len(b.jobs),42)
        self.assertEqual(len([j for j in b.jobs.values() if j.age==d.GRID[1]]),6)

    def test_dispatch_restores_backfill(self):
        gate=q.Gate(self.out)
        gate.finished.touch()
        gate.begin()
        dest=self.out/'saved.json'
        b=q.Batch(self.out,gate,'smoke',self.out,limit=1)
        with patch.object(q.pool,'safe',return_value=True),patch.object(q,'demand',return_value=1):
            self.assertTrue(b.run([q.Task(dest,save,(dest,dict(done=True)))]))
        self.assertTrue(read(dest)['done'])
        self.assertEqual(gate.demand(),0)
        gate.release()
        self.assertTrue(gate.finished.exists())
