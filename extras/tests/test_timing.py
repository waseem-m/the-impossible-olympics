"""Shift the whole announced event and measure the following two seconds."""
from pathlib import Path
import copy
import json
import numpy as np
import unittest

from measure import body_metrics,spec
from practice import ROOT,environment
from running import Run,worlds,changes,shifted,EVENTS
from extra_meet import Race,Ticket,entrant,replay


def synthetic(event,offset,stop=2500):
    e=Run(dict(task="physics",parent=True))
    e.reset(options=dict(key=91001,event=event,move_steps=offset))
    e.t=stop
    e.fallen=e.t<e.limit
    x=(np.arange(stop+1)/125.)**2
    info=body_metrics(e,[],x,[],full=False)[0]
    e.close()
    return info

from tests.evidence import recorded


class Timing(unittest.TestCase):
    @recorded
    def test_calendar(self):
        d=json.loads((ROOT/"design/timed.json").read_text())
        for event in EVENTS[1:]:
            exact=d["timed/"+event+"Exact"]
            other=d["timed/"+event+"Move"]
            assert exact==dict(other,move_by=0)
            f,c=spec("physics",Path(exact["init"]).relative_to("results").with_suffix("").as_posix())
            self.assertEqual(environment(exact).observation_space,environment(c).observation_space)
            times=set()
            for key in range(100):
                ref=worlds(event,2500)
                self.assertEqual(changes(exact,key,2500),ref)
                plan=changes(other,key,2500)
                delay=plan[1][0]-625
                times.add(delay)
                self.assertLessEqual(abs(delay),200)
                self.assertEqual(plan,shifted(event,2500,delay))
                self.assertEqual([a[1] for a in ref],[a[1] for a in plan])
                self.assertEqual(plan[-1][0]-plan[1][0],ref[-1][0]-625)
            self.assertTrue(min(times)<0<max(times))
        for mode,n in [("moon",900),("ice",-500),("mix",450),("earth",0),("ice",.3)]:
            with self.assertRaises(ValueError):
                shifted(mode,2500,n)

    def test_alert_and_response(self):
        e=Run(dict(task="physics",alert=True))
        for event in EVENTS[1:]:
            for shift in [-250,0,250]:
                e.reset(options={"event":event,"move_steps":shift,"key":92006})
                activation=625+shift
                e.t=activation-251
                self.assertFalse(e.obs()[-8:].any())
                e.t=activation-250
                w=e.plan[1][1]
                self.assertEqual(e.obs()[-8+w],1.)
                e.t=activation-1
                self.assertAlmostEqual(e.obs()[-4+w],.996,places=6)
                u=np.full(6,.4)
                e.step(u)
                self.assertEqual(e.w,w)
                np.testing.assert_array_equal(e.data.ctrl,u)
                e.step(u)
                np.testing.assert_allclose(e.data.ctrl[3:],u[3:]*(.35 if w==3 else 1.))
                b=e.plan[-1][0]
                t=b/125.
                for stop in (2500,b+72,b,b-1):
                    r=synthetic(event,shift,stop)
                    self.assertAlmostEqual(r["post2"],min(t+2,stop/125.)**2-min(t,stop/125.)**2)
                    if event=="mix" and not shift:
                        self.assertAlmostEqual(r["post2"],r["x17"]-r["x15"])
        e.close()

    @recorded
    def test_medley_preview_compatibility(self):
        lineup=[entrant("Runner "+str(i),"pilot","physics","physics8/medley/128") for i in range(3)]
        m=Race(Ticket("mix",key=91001),lineup)
        m.advance(20.)
        record=m.record()
        earlier=copy.deepcopy(record)
        for r in earlier["results"]:
            self.assertAlmostEqual(r["x17"]-r["x15"],r["post2"])
            r.pop("x17")
            r["post2"]=r["x14"]-r["x12"]
        self.assertEqual(replay(earlier,lineup).record(),record)
        earlier["results"][0]["post2"]+=1.
        with self.assertRaises(ValueError):
            replay(earlier,lineup)


if __name__=="__main__":
    unittest.main()

