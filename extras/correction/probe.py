"""Corrected ancestry probes in a disposable namespace with genuine lane replay."""
import os
from pathlib import Path
from tempfile import mkdtemp
import numpy as np, torch
from .provenance import LOCAL,semantics,checksum
from .ancestry import FX,read,run_fit,freeze,tier
from .inventory import plans,T
from .continuity import learn,Yielded
from tier1.obstacles import card,courses
from tier1.refinement import Lesson,SETTINGS
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from fixed_race.distill_hpo import check_packets

def motor(path):
    def model():
        env=DummyVecEnv([lambda i=i:Lesson('biped',card('spring')['cfg'],84112,i,'randomized',
                                         choices=courses('biped',3)) for i in range(8)])
        return PPO('MlpPolicy',env,seed=84112,**SETTINGS)
    os.environ['CORRECTION_RESUME']='probe'
    for tag in ('split','whole'):(path/tag).mkdir()
    marker=os.environ['V2_PAUSE']
    try:
        os.environ['V2_PAUSE']=str(path/'yield')
        learn(model(),4096,path/'whole',[])
        (path/'yield').touch()
        try:learn(model(),4096,path/'split',[])
        except Yielded:pass
        else:raise AssertionError('no safe interruption')
        (path/'yield').unlink()
        learn(model(),4096,path/'split',[])
    finally:
        os.environ.pop('CORRECTION_RESUME')
        os.environ['V2_PAUSE']=marker
    paths=[path/m/'recover/4096.pt' for m in ('split','whole')]
    from hpo.preflight import equal
    a,b=(torch.load(p,weights_only=False) for p in paths)
    for k in ('policy','optimizer','torch','updates','starts','obs','steps','python','numpy'):
        if k in ('starts','obs','numpy'):np.testing.assert_array_equal(a[k][1] if k=='numpy' else a[k],b[k][1] if k=='numpy' else b[k])
        else:assert equal(a[k],b[k]),k

def probe():
    root=Path(mkdtemp(prefix='ancestry-probe-',dir=LOCAL))
    motor(root)
    samples=['geometry/207733-randomized','follow/learned-layout-rival/208041-treatment',
             'follow/domain-randomization/208041-treatment','sd/living-randomized/k0.500000-lr1.00/208042']
    book=plans()
    passed={}
    for k in samples:
        q=book['runs'][k]
        j=q['job']
        step=j['cfg']['lanes']*j['cfg']['steps']
        for tag,ages in (('split',[step,step*2]),('whole',[step*2])):
            path=root/k/tag
            freeze(path/'job.json',j)
            for age in ages:
                if run_fit(q['kind'],path,age,Path(os.environ['V2_PAUSE'])) is None:return None
        check_packets(*(root/k/m/f'state-{step*2}.pt' for m in ('split','whole')))
        passed[k]=step*2
    return dict(semantics=semantics(),motor='identical',paired=passed,root=str(root))
