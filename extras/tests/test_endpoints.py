"""Audit planning on practice sources. This module never looks up a score bank."""
from collections import Counter
import unittest
from unittest.mock import patch

from endpoints import contrasts,add_fields,estimates
from survey import tests as conditions
from findings import difference,stages
from tools.matching import pairs

from tests.evidence import recorded, DATA


class Match(unittest.TestCase):
    @recorded
    def test_inference_only_readings_bill_the_actual_checkpoint(self):
        from compare import ROOT,ancestry,spec,sha
        base="adaptive1/jump/1280"
        if not (DATA/(base+".pt")).exists():
            self.skipTest("requires the early development policy")
        sources=[base]+[q+"-gauge/"+base for q in ("fixed","tall","low")]
        policies={}
        for src in sources+["Jolt"]:
            path,cfg=spec("cat",src)
            policies["cat/"+src]=dict(file=str(path.relative_to(ROOT)),weights=sha(path),cfg=cfg)
        rows=list(ancestry(policies))
        self.assertEqual([r["condition"] for r in rows],sources+["Jolt"])
        self.assertEqual([r["source"] for r in rows],[base]*4+["Jolt"])
        self.assertEqual(len({r["ancestry_decisions"] for r in rows[:4]}),1)
        self.assertEqual(len({r["parent_chain"] for r in rows[:4]}),1)
        policies["cat/"+sources[1]]["weights"]="corrupt"
        with self.assertRaises(AssertionError):
            list(ancestry(policies))

    def test_one_goal_per_pair_and_condition(self):
        rows=list(contrasts())
        from pathlib import PurePosixPath
        domains={(str(PurePosixPath(q["first"]).parent),str(PurePosixPath(q["second"]).parent)) for q in rows}
        self.assertEqual(domains,{(a,b) for a,b,settings in pairs()})
        grid=Counter((q["first"],q["second"],q["event"],q["level"]) for q in rows)
        self.assertEqual(set(grid.values()),{1})
        self.assertTrue(any(q["task"]=="physics" and q["event"]=="leg" for q in rows))

    def test_only_missing_conditions_added(self):
        fields={"cat":[["already","cat","adaptive1/jump/1280",["cat"],["high"]]],
                "walk":[],"physics":[],"pool":[]}
        add_fields(fields)
        n=sum(map(len,fields.values()))
        add_fields(fields)
        self.assertEqual(n,sum(map(len,fields.values())))
        all_trials=Counter((t,s,ev,h or "") for f in fields.values() for row in f for _,t,s,ev,h in conditions(row))
        for q in contrasts():
            for lane in ("first","second"):
                self.assertEqual(all_trials[q["task"],q[lane],q["event"],q["level"]],1)

    def test_repeated_policy_keeps_one_record(self):
        q=dict(first="one",second="two",task="pool",event="pool",level="",setting="root",seed=7821)
        def rows(label,source,x):
            return [dict(source=source,label=label,key=k,metres=m,event="pool",level="",root=0,rms_drift=0.)
                     for k,m in zip((1,2),x)]
        one=rows("One","one",[.3,.5])
        other=rows("Also one","one",[.3,.5])
        two=rows("Two","two",[.7,.1])
        with patch("endpoints.contrasts",return_value=[q]),patch("findings.KEYS",[1,2]):
            r=list(estimates({"pool":one+two+other},difference))[0]
            self.assertEqual(r["n"],2)
            self.assertAlmostEqual(r["se"],.4)
            self.assertAlmostEqual(r["difference"],0.)
            other[1]["metres"]=.4
            with self.assertRaises(AssertionError):
                list(estimates({"pool":one+two+other},difference))

    def test_practice_curve_matches_zero_and_weights_both_endpoints(self):
        from tools.order_progress import table,schedule
        design={"a/"+tag:dict(task="walk",seed=1,bar_order=tag,rounds=4,interval=2)
                for tag in ("rise","shuffle")}
        self.assertEqual(6,len(schedule(design)))
        scores=[dict(task="walk",level=level,source=job+"/"+str(step),
                     key=key,digest=str(key),jumps=j,metres=2,finish=0,all_jumps=0,hits=1)
                for job in design for step,j in [(0,1),(2,1),(4,7)]
                for key in (1,2) for level in ("high","varied")]
        curves,averages=table(scores,design,[1,2])
        self.assertEqual(len(curves),12)
        self.assertEqual(len(averages),4)
        self.assertEqual(averages[0]["average"],2.5)
        scores[0]["digest"]="different"
        with self.assertRaises(AssertionError):
            table(scores,design,[1,2])

    def test_actual_exposure_may_differ_from_assignments(self):
        from endpoints import order_sources
        from findings import exposure
        from running import HEIGHT_BANDS
        data=dict(steps=4096,bands=list(map(list,HEIGHT_BANDS)),opened=[4]*7,
                  seen=[4,4,4,3,3,1,0],decisions=[61,36,40,55,44,17,0])
        bands=list(exposure(data,3,4096))
        self.assertEqual(bands[5]["seen_fraction"],.25)
        self.assertEqual(bands[-1]["actions"],0)
        self.assertEqual(bands[6]["assigned"],4)
        self.assertEqual(bands[3]["action_share"],55/4096)
        for task in ("cat","walk"):
            self.assertEqual(len(dict(order_sources(task))),4)
        for bad in (dict(opened=[3]*7),dict(seen=[5]*7),dict(decisions=[1]*7)):
            with self.assertRaises(AssertionError):
                list(exposure(dict(data,**bad),3,4096))

    def test_first_failure_and_all_later_jumps(self):
        from findings import hurdle_series
        starts=[]
        bars=[]
        for i,bad in enumerate(("hit","low","partial","missing","fall","perfect")):
            who=dict(task="walk",level="high",label="race",source="x",key=i)
            starts.append(dict(**who,jumps=7-int(i<4),clean=7-int(i in (0,2,3)),hits=int(i==0),
                               finish=int(i!=4),all_jumps=int(i==5)))
            for j in range(1,8):
                # A synthetic sequence can still have a later verified jump.
                wrong=i<4 and j==i+1
                hit=int(wrong and i==0)
                bars.append(dict(**who,bar=j,jump=int(not wrong),flight=.06 if wrong else .11,
                                 clean=int(not wrong or i==1),stable=1,
                                 passed=-1 if wrong and i in (2,3) else 42,
                                 cross=-1 if wrong and i==3 else 37,hit=22 if hit else -1))
        a=list(hurdle_series(starts,bars[::-1]))
        self.assertEqual([r["streak"] for r in a],[5,4,3,2,2,2,2])
        for j,k in enumerate(("hit_first","other_pass","incomplete","absent")):
            self.assertEqual(a[j][k],1)
        self.assertEqual(a[3]["jump_per_encounter"],1.)
        self.assertEqual(a[6]["jumps"],6)
        self.assertEqual(a[6]["streak_and_finish"],1)
        with self.assertRaises(AssertionError):
            list(hurdle_series(starts,bars+bars[:1]))

    def test_no_recovery_at_twelve_in_medley(self):
        from pathlib import Path
        case=dict(label="finite",key=1,goal=0,finish=0,seconds="12.6",post2="0.625",
                  x5=8,x10=18,x12=21,x14=21.625,x15=21.625,x20=21.625,metres="21.625")
        with patch("findings.rows",return_value=[dict(case,event="leg"),dict(case,event="mix",x17=21.625,post2=0)]):
            leg,mix=stages(Path(""))
        self.assertEqual(leg["recovery"],.625)
        self.assertEqual(leg["end"],0.)
        self.assertNotIn("recovery",mix)
        self.assertEqual(mix["ice"],3.625)
        self.assertEqual(mix["after_mix_2s"],0)
        with patch("findings.rows",return_value=[dict(case,event="mix",x17=21.625)]),self.assertRaises(AssertionError):
            list(stages(Path("")))
        bad=dict(case,event="leg",post2="11.625")
        with patch("findings.rows",return_value=[bad]),self.assertRaises(AssertionError):
            list(stages(Path("")))

