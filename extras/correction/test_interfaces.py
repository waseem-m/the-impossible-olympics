import unittest,numpy as np,subprocess,os
from pathlib import Path
from .inventory import plans,S,read,G,FX
from .provenance import EXTRAS
from athlete_audit.benchmark import reader

class Interfaces(unittest.TestCase):
    def test_measured_gauges(self):
        from fixed_race.interventions import RandomPhysics
        from tier1.lane import Lane
        from arena_runtime.engine import Run
        j=read(FX/'followups/domain-randomization/runs/208041-treatment/job.json')
        e=RandomPhysics(j,0)
        e.reset()
        parent=e.record
        sense,r=reader(parent,e,20,running=True)
        for w in [1,3,2,0,2,1,0]:
            e.levels((.61,.21,.46));e.world(w)
            q=e.obs()
            a=sense()
            np.testing.assert_allclose(a[18:21],r.gain*q[18:21],atol=1e-6)
            np.testing.assert_allclose(q[21:27],e.parent(a),atol=1e-6)
            self.assertEqual(len(q),33)
        # Compare live engine's implementation on the same actual simulator state.
        from arena_runtime import engine
        live=next(c for c in vars(engine).values() if isinstance(c,type) and c is not Run and issubclass(c,Run) and 'obs' in c.__dict__)
        r.__class__=live
        from types import SimpleNamespace
        r.entry=SimpleNamespace(mode='legacy')
        for w in [1,0,2,3]:
            e.world(w);raw,_=reader(parent,e,20,running=True)
            r.t=e.t;r.w=w
            r.knobs=SimpleNamespace(actual=lambda:1.+e.gauges[w])
            np.testing.assert_allclose(r.obs(),raw(),atol=1e-5)
        e.close()

    def test_spring_has_no_strength_channel(self):
        from fixed_race.distill_transfer import Runner
        for spec in (S/'runs/spring-running').glob('*/*/job.json'):
            j=read(spec);lane=Runner(j,0);lane.reset()
            lane.w=0
            reference=lane.obs().copy()
            for w in (1,2,3,0):
                lane.world(w)
                np.testing.assert_array_equal(reference,lane.obs())
            self.assertEqual(reference.shape,(413,))
            self.assertTrue(np.all(reference[18:]==0))
            lane.close()

    def test_support_by_seed(self):
        import shutil
        node=shutil.which('node') or next((Path.home()/'.nvm/versions/node').glob('*/bin/node'))
        js=(EXTRAS/'population/web/plot.js').read_text()
        part=js[js.index('export const mean'):js.index('export const ageLabel')]+js[js.index('export function supportedPace'):js.index('export function chartModel')]
        subprocess.run([node,'--input-type=module','-e',part+"""
        for(let n=0;n<=3;n++){
          let v=[0,1,2].map(i=>({r:{seed:i},joint:i<n?20:19,pace:0.5}));
          let a=supportedPace(v), b=supportedPace(v.reverse());
          if(JSON.stringify(a)!==JSON.stringify(b)||a.pace!==(n===3?.5:null)
             ||a.support!==n+"/3 eligible")throw Error("seed support")
        }
        """],check=True)
