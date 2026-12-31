"""No policy execution. Synthetic scoring controls and a read-only support cross-check."""
from collections import Counter
import csv
from functools import wraps
import sys
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from .safety import Hold, data, sha

WORKSPACE = Path(__file__).resolve().parents[3]
PYTHON = WORKSPACE/".venv/bin/python"


def sample(n=2):
    from . import endpoint_stats as s
    spec=dict(version="fixture-v1",semantics="synthetic",participants={})
    cases={}
    for cfg in s.CONFIGS[:n]:
        for j,seed in enumerate(s.SEEDS):
            key=f"{cfg}-{seed}-{s.BUDGET}"
            spec['participants'][key]=dict(config=cfg,seed=seed)
            cases[key]={}
            for c,arm in enumerate("ABC"):
                cases[key][arm]={24:[],48:[]}
                for d,rows in cases[key][arm].items():
                    for tier,count in s.SPLITS.items():
                        for i in range(count):
                            done=(i+j+c)%7!=1 and not (tier=="hard" and d==48 and j==2 and i>=15)
                            t=d/(4+j/12+c/10+i/120) if done else None
                            rows.append(dict(key=s.FIRST+len(rows),tier=tier,distance=d,start="s",
                                             layout=[],physics="p",dt=.002,repeats=d//24,finish=done,
                                             prefix=3*d//24 if done else 0,commands=123,elapsed=1,
                                             time=t,failure=None if done else "fall",metres=1,peak=2))
    return spec,cases


def project_test(test):
    """The worker uses the project venv. Verify all real output there even during system preflight."""
    @wraps(test)
    def run(self):
        if Path(sys.prefix).resolve()==PYTHON.parent.parent.resolve():
            return test(self)
        with tempfile.TemporaryDirectory() as tmp:
            result=subprocess.run([str(PYTHON),"-B","-m","unittest","-v",self.id()],
                cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,
                env=dict(os.environ,MPLCONFIGDIR=tmp,MPLBACKEND="Agg",OMP_NUM_THREADS="1",
                         OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"),timeout=165)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("Ran 1 test",result.stderr)
            self.assertIn("... ok",result.stderr)
            self.assertNotIn("skipped",result.stderr)
    return run


@unittest.skipUnless(PYTHON.is_file(),"Private numerical environment required")
class EndpointStatistics(unittest.TestCase):
    @project_test
    def test_support_and_compounding(self):
        from . import endpoint_stats as s
        raw=[[[6.]*n+[None]*(32-n),[5.]*32,[4.]*32] for n in (19,20,21)]
        conditions,pairs,abc=s.cell(raw,24)
        s.verify(raw,24,(conditions,pairs,abc))
        self.assertEqual(pairs[3]["joint"],60)
        self.assertEqual([r["supported"] for r in pairs[:4]], [False,True,True,False])
        self.assertTrue(all(row["delta_mps"] is None for row in abc[3::4]))
        self.assertTrue(pairs[7]["supported"])
        raw=[[[6.]*24+[None]*8,[5.]*32,[4.]*16+[None]*8+[4.]*8]]*3
        _,pairs,abc=s.cell(raw,24)
        self.assertTrue(pairs[3]["supported"] and pairs[7]["supported"])
        self.assertFalse(abc[3]["supported"])
        # All pairs have 20 joint finishes but just 14 finish all three.
        raw=[[[None if 6*c<=i<6*(c+1) else 6. for i in range(32)] for c in range(3)]]*3
        _,pairs,abc=s.cell(raw,24)
        self.assertTrue(all(r["supported"] for r in pairs))
        self.assertTrue(all(not r["supported"] for r in abc))
        for final,expected in ((1.21,21),(.99,-1)):
            raw=[[[6.]*32,[6./1.1]*32,[6./final]*32]]*3
            tables=s.cell(raw,24)
            s.verify(raw,24,tables)
            self.assertAlmostEqual(tables[2][-1]["change_pct"],expected)
        raw=[[[6.]*n+[None]*(32-n),[6./factor]*32,[4.]*32] for n,factor in ((20,2),(30,3),(32,1))]
        tables=s.cell(raw,24)
        self.assertAlmostEqual(tables[2][3]["change_pct"],100)
        tables[2][3]["change_pct"]=0
        with self.assertRaises(Hold):s.verify(raw,24,tables)

    @project_test
    def test_matched_resampling_and_scenario_rejection(self):
        from . import endpoint_stats as s
        import numpy as np
        raw=[[[6. if i%2==0 else None for i in range(32)],[5.]*32,[4.]*32],
             [[6. if i%2 else None for i in range(32)],[5.]*32,[4.]*32],
             [[6.]*32,[5.]*32,[4.]*32]]
        row=s.cell(raw,24)[1][3]
        self.assertAlmostEqual(row["change_pp_lo"],100/3)
        self.assertAlmostEqual(row["change_pp_hi"],100/3)
        indices=np.random.default_rng(648).integers(32,size=(2000,32))
        np.testing.assert_array_equal(s.design(32)[1] ,np.bincount(indices[0],minlength=32))
        raw=[[[6.]*20+[None]*12,[5.]*20+[None]*12,[4.]*20+[None]*12]]*3
        weights=s.design(32).copy()
        weights[1]=0
        weights[1,-1]=32
        from unittest.mock import patch
        with patch.object(s,"design",return_value=weights):
            self.assertIsNone(s.cell(raw,24)[1][0]["change_pct_hi"])
        for error in ("missing","duplicate","cross-seed","permuted"):
            spec,rows=sample(1)
            group=rows[next(iter(rows))]["B"][24]
            if error=="missing":group.pop()
            if error=="duplicate":group[1]=group[0]
            if error=="cross-seed":group[0]["start"]="other"
            if error=="permuted":group.reverse()
            with self.assertRaises(Hold):s.analyse(spec,rows,lambda:None)

    @project_test
    def test_archived_support_counts(self):
        from . import endpoint_stats as s
        a=WORKSPACE/'rl-final/extras/results/artifacts/final-robustness-v1'
        c=WORKSPACE/'rl-correction-local/scientific-correction-v2/common'
        cells=Counter()
        for config in s.CONFIGS:
            for seed in s.SEEDS:
                for n in (1,2):
                    filename=f"races/validation/{n}/{config}-{seed}-{s.BUDGET}.json"
                    old,current=[data(root/filename)['rows'] for root in (a,c)]
                    self.assertEqual(sha(c/filename),data((c/filename).with_suffix('.proof'))['sha'])
                    self.assertEqual([r['key'] for r in old],[r['key'] for r in current])
                    for tier in s.SPLITS:
                        support=sum(x["finish"] and y["finish"] and x["tier"]==tier
                                    for x,y in zip(old,current,strict=True))
                        if support<20:cells[config,n,tier]+=1
        self.assertEqual((sum(cells.values()),len(cells)),(31,16))
        self.assertEqual(sum(t=="hard" and n==2 for _,n,t in cells),8)

    @project_test
    def test_private_report_readback(self):
        from . import endpoint_report as report
        spec,rows=sample(8)
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            spec["historical_overrun"]={"key":1744101110}
            cutoff="2026-12-29T17:44:56+02:00"
            summary=report.build(out,spec,rows,lambda:None,cutoff=cutoff)
            self.assertEqual((summary['races'],summary['cells'],summary['contrasts']),(8448,144,432))
            for name,h in summary['files'].items():
                self.assertEqual(h,sha(out/name))
            self.assertEqual(len(list(out.glob('*.svg'))),6)
            self.assertEqual(len(list(out.glob('*.png'))),6)
            html=(out/'index.html').read_text()
            self.assertIn("Supplementary matched evaluation",html)
            self.assertIn("1744101110",html)
            self.assertNotIn("http://",html)
            with (out/'races.csv').open() as f:self.assertEqual(sum(1 for _ in f),25345)
            with (out/'by-configuration.csv').open() as f:
                records=list(csv.DictReader(f))
            self.assertEqual(len(records),144)
            for row in records:
                if row['tier']=='hard' and row['distance']=='48':
                    self.assertEqual(row['supported'],'False')
                    self.assertEqual(row['delta_mps'],'')
                    self.assertEqual(row['change_pct_lo'],'')
            self.assertEqual(data(out/"verification.json")["evidence_cutoff"],cutoff)
            from PIL import Image
            from xml.etree import ElementTree
            for path in out.glob("*.png"):
                with Image.open(path) as img:
                    self.assertIn(cutoff,img.info["Description"])
            for path in out.glob("*.svg"):
                visible=[node.text for node in ElementTree.parse(path).iter("{http://www.w3.org/2000/svg}text")]
                self.assertIn("Evidence cutoff "+cutoff,visible)
            self.assertEqual(len(list(out.glob("*.csv"))),6)
            for path in out.glob("*.csv"):
                with path.open() as handle:
                    self.assertEqual({r["evidence_cutoff"] for r in csv.DictReader(handle)},{cutoff})
            for tag,count in (("caption",3),("figcaption",6)):
                captions=html.split("<"+tag+">")[1:]
                self.assertEqual(len(captions),count)
                for part in captions:
                    self.assertIn(cutoff,part.split("</"+tag+">")[0])
            with self.assertRaises(Hold):report.build(out,spec,rows,lambda:None,cutoff=cutoff)
