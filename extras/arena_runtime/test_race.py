import copy
import json
from pathlib import Path
from shutil import copyfile
import tempfile
import unittest

import numpy as np

from arena_runtime.registry import Registry,LIVE,ROOT
from arena_runtime.settings import Ticket,Physics,DEFAULT,winners
from arena_runtime.race import Race,rerun,save
from arena_runtime.engine import hash_arrays
from extra_meet import Lane as Original,Ticket as Native,manifest
from practice import sha


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = Registry()

    def race(self,*args,**kwargs):
        return Race(Ticket(*args,**kwargs),self.book)

    def test_incompatible_and_out_of_bounds(self):
        invalid = [dict(names=()),dict(names=("Stride","Surge")),dict(names=("Unknown",)),
            dict(event="pool",names=("Point",),physics=Physics(gravity=90)),
            dict(event="pool",names=("Point",),barriers=True),dict(key=-1),dict(seconds=True),
            dict(seconds=19),dict(event="hurdles",heights=[4]*7),dict(heights=[25]*7),
            dict(event="hurdles",gap_cm=20),dict(plan=((120,DEFAULT),)),
            dict(plan=((600,DEFAULT),(600,DEFAULT)))]
        for item in invalid:
            with self.subTest(item=item),self.assertRaises(ValueError):
                self.race(**item)
        for d in [dict(gravity=10),dict(drive=1),dict(grip=101.5),dict(density=20),dict(current=300)]:
            with self.assertRaises(ValueError):
                Physics(**d)
        with self.assertRaises(ValueError):
            self.race().advance(25)

    def test_every_shipped_checkpoint(self):
        weights = set()
        for name in self.book.names:
            entry = self.book[name]
            e = "pool" if entry.body=="pool" else "hurdles"
            r = self.race(event=e,names=(name,),key=43110813)
            l, = r.lanes
            self.assertEqual((len(l.q),l.calls),(1,0))
            r.advance(200)
            self.assertEqual(l.calls*l.period,200)
            self.assertTrue(np.isfinite(l.shape(200)).all())
            self.assertTrue(np.all(abs(l.last_action)<=1))
            weights.add(entry.digest)
        self.assertGreaterEqual(len(weights),98)
        for p in list(LIVE.glob("**/*.pt"))+list((ROOT/"sprint80/weights").glob("*.pt")):
            self.assertIn(sha(p),weights,p.name)

    def test_multiple_libraries_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp)/str(i) for i in range(2)]
            for i,folder in enumerate(dirs):
                folder.mkdir()
                entry = self.book[("Jolt","Stride")[i]]
                copyfile(entry.path,folder/"model.pt")
                card = dict(name="Guest "+str(i),group="Guests",age="Test",
                            file="model.pt",sha256=entry.digest,like=entry.title)
                (folder/"manifest.json").write_text(json.dumps(dict(version="arena-1",entries=[card])))
            plus = Registry([*dirs,dirs[0]])
            self.assertEqual(len(plus.names),len(self.book.names)+2)
            r = Race(Ticket(names=("Guest 0","Guest 1")),plus)
            r.advance(400)
            self.assertTrue(all(a.calls>0 for a in r.lanes))
            card["name"] = "Guest 0"
            (dirs[-1]/"manifest.json").write_text(json.dumps(dict(version="arena-1",entries=[card])))
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                Registry(dirs)

    def test_intervention_boundary_and_native_motors(self):
        args = dict(names=("Atlas","Relay","Spring"),key=46021999)
        live,ref = self.race(**args),self.race(**args)
        live.advance(1140)
        p = Physics(gravity=42,grip=16,drive=23)
        self.assertEqual(live.intervene(p),1200)
        self.assertEqual(live.active,DEFAULT)
        live.advance(1200)
        ref.advance(1200)
        for a,b in zip(live.lanes,ref.lanes,strict=True):
            np.testing.assert_array_equal(a.q,b.q)
            self.assertEqual(a.cmd.hexdigest(),b.cmd.hexdigest())
            self.assertEqual(a.m.opt.gravity[2],a.e.gravity*.42)
            np.testing.assert_array_equal(a.m.geom_friction[:,0],a.e.coeff*.16)
        self.assertFalse(live.pending)
        live.advance(1400)
        ref.advance(1400)
        for a,b in zip(live.lanes,ref.lanes,strict=True):
            self.assertFalse(np.array_equal(a.q,b.q))
            exp = a.last_action.astype(float)
            exp[:3] *= .23 if a.e.cat else 1.
            exp[3:] *= 1. if a.e.cat else .23
            np.testing.assert_array_equal(a.d.ctrl,exp)
        np.testing.assert_array_equal(live.lanes[0].last_obs[17:20],np.array([-.58,-.84,-.77],np.float32))
        self.assertEqual(live.intervene(),1400)
        self.assertEqual(live.active,DEFAULT)
        self.assertEqual(live.intervene(push=-130),1400)
        for l in live.lanes:
            if not l.done:
                self.assertEqual(l.d.xfrc_applied[l.e.torso,0],-130)
        live.advance(1600)
        self.assertEqual(live.push,0)
        self.assertEqual(live.active,DEFAULT)

    def test_inference_reproduction_and_tampering(self):
        r = self.race(event="mix",names=("Jolt","Glide","Jolt"),key=46130923)
        r.advance(1420)
        r.intervene(Physics(gravity=51,drive=37))
        r.advance(3200)
        r.intervene(push=90)
        r.advance(7120)
        r.intervene()
        receipt = r.finish()
        self.assertEqual(receipt["lanes"][0],receipt["lanes"][2])
        self.assertIsNot(r.lanes[0].m,r.lanes[2].m)
        self.assertIsNot(r.lanes[0].d,r.lanes[2].d)
        self.assertEqual(receipt["lanes"][0]["calls"],400)
        self.assertEqual(receipt["lanes"][0]["substeps"],2000)
        with tempfile.TemporaryDirectory() as tmp:
            actual = json.loads(save(r,tmp).read_text())
            self.assertEqual(rerun(actual,self.book).receipt(),actual)
        for slot in ("controller","commands","trace"):
            other = copy.deepcopy(receipt)
            other["lanes"][1][slot] = "0"*64
            with self.assertRaises(ValueError):
                rerun(other,self.book)

    def test_native_trajectories(self):
        for event,role in (("moon","moon"),("mix","all"),("cat","catRace"),("walk","walkRace"),("pool","Surge")):
            spec = manifest()["runners"][role]
            native = Original(Native(event=event,key=42122529),spec,0)
            while not native.done:
                native.sample(native.e.w if event!="pool" else 0)
            r = self.race(event="hurdles" if event in ("cat","walk") else event,
                names=(spec["name"],),key=42122529)
            row = r.finish()["lanes"][0]
            self.assertEqual(row["trace"],hash_arrays(np.stack(native.q)))
            self.assertEqual(row["metres"],native.e.x)

    def test_pool_equality_and_fluid(self):
        a,b = [self.race(event="pool",names=("Surge",),key=58378511) for _ in range(2)]
        a.advance(2220)
        self.assertEqual(a.intervene(Physics(current=-37,density=72,viscosity=246)),2240)
        a.advance(2240)
        b.advance(2240)
        np.testing.assert_array_equal(a.lanes[0].q,b.lanes[0].q)
        self.assertEqual(a.lanes[0].m.opt.wind[0],-.37)
        with self.assertRaises(ValueError):
            a.intervene(push=40)
        self.assertNotEqual(a.finish()["lanes"][0]["trace"],b.finish()["lanes"][0]["trace"])
        rerun(a.receipt(),self.book)

    def test_custom_track_extended_race(self):
        r = self.race(event="leg",names=("Blitz","Spring"),barriers=True,seconds=100,
                   first_cm=650,gap_cm=870,heights=(15,16,17,18,19,20,21))
        for l in r.lanes:
            self.assertEqual(len(l.e.bars),35)
            self.assertEqual(l.e.bars,r.ticket.course())
            for j,(_x,h) in enumerate(l.e.bars):
                gate = l.m.geom(f"gate{j}")
                self.assertAlmostEqual(gate.pos[0]-l.e.x0,6.50+j*8.70)
                self.assertAlmostEqual(gate.size[2]*2,h)
                self.assertEqual(h,(15+j%7)/100.)
                self.assertTrue(gate.conaffinity)
        d = r.finish()
        self.assertEqual(d["lanes"][0]["substeps"],10000)
        for result in d["lanes"]:
            self.assertEqual(result["legal"],not result["fall"] and
                             all(b["jump"] and b["hit"]<0 for b in result["bars"]))

    def test_time_program(self):
        r = self.race("earth",("Blitz",),plan=[(800,Physics(gravity=30)),(1400,Physics(grip=6))])
        r.advance(800)
        self.assertEqual(r.active.gravity,30)
        r.intervene(Physics(drive=29))
        r.advance(1400)
        self.assertEqual(r.active.drive,29)
        r.intervene()
        self.assertEqual(r.active.grip,6)

    def test_places(self):
        f = dict(legal=False,mm=60000)
        p = dict(legal=True,mm=100)
        q = dict(legal=True,mm=101)
        self.assertEqual(winners([f,f]),[])
        self.assertEqual(winners([p,q,f]),[2])
        self.assertEqual(winners([p,p,f]),[1,2])


if __name__=="__main__":
    unittest.main()
