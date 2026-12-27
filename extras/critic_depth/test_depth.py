"""Synthetic races and dispatch fixtures. No historical test scores required."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, Mock

from finish_line import data, pool
from critic_study import core
from tier1.common import save, sha, read
from . import confirmation as c, design as d, training


class Depth(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)

    def test_new_archive_can_be_probed(self):
        from shutil import disk_usage
        leaf=self.out/'new'
        with patch.object(d,'artifacts',return_value=leaf):
            self.assertGreater(disk_usage(d.root()).total,0)
            self.assertEqual(d.root(),leaf)

    def test_full_matched_grid(self):
        self.assertEqual(len(set(d.RUNS)),21)
        self.assertEqual(len(d.ADDED),8)
        self.assertEqual(d.END,25165824)
        self.assertEqual(sum(w==64 for p,w,s in d.RUNS),9)
        self.assertEqual(len({d.path(self.out,r) for r in d.RUNS}),21)
        jobs,links=training.work(self.out,d.END)
        self.assertEqual(len(jobs),21)
        self.assertEqual([a[1][1] for _,_,a in jobs[:3]],[256]*3)
        self.assertEqual(len({q for group in links.values() for q,_,_ in group}),105)
        self.assertTrue(all(p.is_relative_to(self.out) for p in links))

    def test_panels(self):
        d.check_keys()
        for stage in core.STAGES:
            short,long=[d.cases(stage,n) for n in (1,2)]
            self.assertEqual([q['key'] for q in short],[q['key'] for q in long])
            self.assertEqual([sum(q['tier']==t for q in short) for t in data.TIERS],[32,96,48])
            self.assertEqual(data.layout(short[0]),data.layout(long[0])[:3])
            self.assertEqual(len(data.layout(long[-1])),6)

    def test_interaction(self):
        def group(speed,finish):
            return [dict(key=i,physics='a',start='a',layout=[],distance=24,time=24/speed,
                         tier='hard',finish=i<finish) for i in range(40)]
        q=c.contrast(group(5,34),group(4,30),group(4.5,31),group(4,29))
        self.assertAlmostEqual(q['completion'],.05)
        self.assertAlmostEqual(q['speed'],.5)
        self.assertEqual(q['joint'],29)
        self.assertIsNone(c.contrast(*[group(4,n) for n in (40,40,40,19)])['speed'])
        with self.assertRaises(AssertionError):
            c.contrast(group(4,40)[::-1],*[group(4,40) for _ in range(3)])

    def test_all_ages_without_reselection(self):
        def rank(out,table,p,i):
            age=int(i.split('-')[-1])
            return (age==d.ADDED[3]) if '-w64-' in i else (age==d.GRID[1])
        with patch.object(c.selection,'stats',side_effect=lambda out,t,ids:dict.fromkeys(ids)), \
             patch.object(c.route,'quality',side_effect=rank):
            sel=c.select(self.out)
        self.assertEqual(len(sel['selected']),21)
        self.assertEqual(len(sel['methods']),12)
        for pair in sel['methods']['Mix2-256-selected']:
            self.assertTrue(pair['treatment'].endswith('-786432'))
            self.assertTrue(pair['control'].endswith('-'+str(d.ADDED[3])))
        save(self.out/'races/fresh1/receipt.json',{})
        with self.assertRaises(RuntimeError):
            c.lock(self.out)
        tags={k:[] for k in ('protocol','extension','selection')}
        for tag in tags:
            save(self.out/(tag+'.json'),{})
            tags[tag]=sha(self.out/(tag+'.json'))
        tags['keys']={s:[q['key'] for q in d.cases(s,1)] for s in core.STAGES}
        save(self.out/'confirmation-lock.json',tags)
        with patch.object(c,'select',side_effect=RuntimeError):
            self.assertEqual(c.lock(self.out),tags)
        save(self.out/'extension.json',{'change':1},replace=True)
        with self.assertRaises(AssertionError):
            c.lock(self.out)

    def test_dependency_and_restart(self):
        producer,child=[self.out/k for k in ('producer','child')]
        def follow():
            self.assertTrue(producer.exists())
            save(child,{'ok':True})
        queue=pool.Dispatch(self.out,self.out)
        queue.gate=Mock()
        queue.gate.workers.return_value=0
        jobs=[(producer,save,(producer,{}))]
        with ThreadPoolExecutor(1) as queue.executor, patch.object(pool,'safe',return_value=True):
            for _ in range(2):
                self.assertTrue(queue.batch('test',jobs,after={producer:[(child,follow,())]}))
                self.assertTrue(read(child)['ok'])
                child.unlink()
            self.assertEqual(queue.count,0)

    def test_copy_guard(self):
        src=self.out/'input'
        dst=self.out/'copy'
        src.write_bytes(b'x')
        d.copy_verified(src,dst,sha(src))
        dst.write_bytes(b'y')
        with self.assertRaises(AssertionError):
            d.copy_verified(src,dst,sha(src))
        self.assertEqual(src.read_bytes(),b'x')
