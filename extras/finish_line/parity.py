"""Local release gate. These checks read development records only."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from academy import exam
from athlete_audit.benchmark import hurdle_heat,reader
from athlete_audit.handoff import handoff
from clinic import sight,visitors
from tier1.obstacles import Track,card
from fixed_race import sim
from .data import DIA, REPAIR, panel, layout, inventory, root, read, save, spacing, interpolate, stamp


def compare(r, living):
    # Independently step a native Clinic track with the same commands. The Academy
    # component follows its own geometry handoff even inside Clinic.
    view=r['view']
    mode=view.partition(':')[2] or 'original'
    plan=next(spacing(0,2,0))['layout']
    key=1744100000
    native=sight.Track.__new__(sight.Track)
    for tr in (a:=Track("biped",card("spring")["cfg"]),b:=Track("biped",card("spring")["cfg"])):
        tr.begin(key,plan)
        e=tr.e
        e.line=48
        e.limit=3000
        e.trace=np.resize(e.trace,(12001,9))
    native.e=b.e
    native.sight=sight.Senses(b.e)
    native.r=native.sight.readout
    native.mode=mode
    get,s=reader(r,a.e,12,running=False)
    control=sim.load(living)
    command=sim.load(r)
    seen=set()
    while True:
        e=a.e
        tick=e.t
        for body in (e,b.e):
            body.t=min(1500,tick)
            body.limit=1500
        native.r.t=b.e.t
        obs=get()
        ref=native.obs()[0] if s else b.e.obs()
        np.testing.assert_array_equal(obs,ref)
        np.testing.assert_array_equal(command(obs),command(ref))
        seen.add(e.next)
        assert obs[17]>=0
        if e.next==6:
            assert not obs[22:64].any()
        if e.stop:
            break
        for body in (e,b.e):
            body.t=tick
            body.limit=3000
        a.sensor.t=min(tick,1500)
        u=control(a.sensor.obs())
        visitors.move(e,a.sensor,u)
        if s:
            # Update the tested specialist reader on exactly the recorded substeps.
            s.t=tick
            sight.Senses.after_step(SimpleNamespace(body=e,readout=s))
        handoff(e,view)
        native.step(u)
        assert e.next==b.e.next and e.stop==b.e.stop
    assert seen==set(range(7)),seen
    return tick


def check(out):
    r,_=inventory()
    interpolate(out/'mix',r)
    evidence={}
    for k in REPAIR:
        act=sim.load(r[k])
        # Native Academy exam on its own course, independent of the shared helper.
        if k=='Ramp':
            key=1744100000
            observations=[]
            with patch.object(exam,'actor',return_value=lambda o:observations.append(o.copy()) or act(o)):
                _,_,original=exam.trial(None,'race',key)
            test=exam.Lesson(record=True)
            test.begin('race',key)
            for obs in observations:
                np.testing.assert_array_equal(test.obs(),obs)
                test.advance(act(obs))
                handoff(test,'academy')
            assert test.stop==original.stop
        evidence[k]=compare(r[k],r['Living'])
    for k in DIA:
        act=sim.load(r[k])
        for n in (1,2):
            q=panel('dev',n)[15]
            args=(r[k],act,q['key'],layout(q),12*n)
            old=sim.jump(*args,line=24*n,retain_trace=True)
            new=sim.jump(*args,line=24*n,native_sensors=True,retain_trace=True)
            assert old==new
    e=SimpleNamespace(next=0,x=1.,bars=[(0.,.1)],geometry=lambda:None,ids=[0],
                      view=SimpleNamespace(geom_xpos=np.array([[.055]]),geom_xmat=np.zeros((1,3))),
                      halves=np.zeros(1),radii=np.zeros(1))
    handoff(e,'academy')
    assert e.next==0
    e.view.geom_xpos[0,0]+=.000001
    handoff(e,'academy')
    assert e.next==1
    save(out/'observation-check.json',dict(at=stamp(),ticks=evidence,controls=DIA))
    print('Observation parity:',evidence,flush=True)


if __name__=='__main__':
    check(root())
