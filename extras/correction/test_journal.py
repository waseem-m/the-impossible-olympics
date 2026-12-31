from . import journal
from .provenance import LOCAL,OUT,check,packet_ok,writer,checksum,compatibility,semantics
from .inventory import read
from .cost import interval
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json,os,shutil
from tier1.common import save

class Durability(TestCase):
    def test_fault_windows(self):
        for name in ('state-rolling-0','state-4096'):
            for stop in ('staged','journal','state','interval','log','progress','marker'):
                with self.subTest(name=name,stop=stop),TemporaryDirectory() as tmp:
                    p=Path(tmp)
                    def cut(step):
                        if step==stop:raise InterruptedError
                    def publish(hook):
                        journal.commit(p,name,4096,'job',lambda f:f.write(b'payload'),
                            [dict(age=4096,optimizer_seconds=1)],0,1,clock=lambda:5,hook=hook)
                    with self.assertRaises(InterruptedError):publish(cut)
                    journal.recover(p,'job')
                    if stop=='staged':
                        self.assertFalse(list(p.glob('state-*.json')))
                        publish(lambda _:None)
                    journal.recover(p,'job')
                    journal.verify(p,read(p/(name+'.json')))
                    self.assertEqual(interval(p,4096),(0,4))
                    self.assertEqual(len((p/'updates.jsonl').read_text().splitlines()),1)
                    self.assertEqual(read(p/'progress.json')['optimizer_seconds'],1)
    def test_older_cost(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            m=dict(age=4096,sha='test',semantics=compatibility()['legacy'])
            save(p/'progress.json',dict(age=4096,started_age=0,seconds=5,increment=4096))
            journal.verify(p,m)
            self.assertEqual(interval(p,4096),(0,5))
            journal.verify(p,dict(m,age=8192))
            self.assertIsNone(interval(p,8192)[1])
            with self.assertRaises(ValueError):packet_ok(dict(m,semantics='unknown'))
    def test_v2_resume(self):
        from .inventory import read
        from .launch import manifest
        from finish_line.practice import train
        from fixed_race.distill_hpo import check_packets
        manifest()
        gate=read(OUT/'gates.json')['release-pilot']['result']
        for w in ['64','128','256']:
            with self.subTest(width=w),TemporaryDirectory() as tmp:
                src=Path(gate['work'])/w/'split'
                dst=Path(tmp)
                for name in ['job.json','state-4096.pt','state-4096.json','policy-4096.json','policy-4096.pt','cost-4096.json','segments/4096.json']:
                    (dst/name).parent.mkdir(exist_ok=True)
                    shutil.copyfile(src/name,dst/name)
                (dst/'updates.jsonl').write_text((src/'updates.jsonl').read_text().splitlines()[0]+'\n')
                train(dst,8192)
                check_packets(src/'state-8192.pt',dst/'state-8192.pt')
                self.assertEqual(read(dst/'state-8192.json')['writer'],writer())
    def test_cat_step_and_update(self):
        from .inventory import FX
        from fixed_race import interventions
        from fixed_race.distill_hpo import check_packets
        from hpo.design import recipe
        from hpo.fit import checkpoint_actor_source
        from fixed_race.distill_transfer import CatHurdles
        import cloudpickle,numpy as np
        records=read(FX.parent/'fixed-distance-v2/registration.json')['roster']
        parent=next(v for v in records.values() if v['name']=='cat-sd1 75204-copy')
        width=checkpoint_actor_source(parent)['mlp_extractor.policy_net.0.weight'].shape[0]
        job=dict(family='wide',method='native-transfer',parent=parent,native_cat_hurdles=True,seed=4021,options=[],
                 cfg=recipe('wide',actor=width,critic=width,lanes=2,steps=32,batch=32))
        e=CatHurdles(job,0)
        e.reset()
        obs=e.step(np.zeros(6))[0]
        twin=cloudpickle.loads(cloudpickle.dumps(e))
        np.testing.assert_array_equal(twin.track.e.obs(),obs)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            for k,grid in [('whole',[128]),('split',[64,128])]:
                save(p/k/'job.json',job)
                for a in grid:interventions.fit(p/k,a,float('inf'),p/'pause')
            check_packets(p/'whole/state-128.pt',p/'split/state-128.pt')

    def test_early_history_clocks(self):
        from . import probe
        from .continuity import learn
        import torch
        # Reuse an already completed matched ancestry probe, never a running lane.
        root=Path(read(OUT/'gates.json')['release-ancestry']['result']['root'])
        q=torch.load(root/'split/recover/4096.pt',map_location='cpu',weights_only=False)
        self.assertEqual(q['steps'],4096)
        for legacy in (True,False):
            with self.subTest(legacy=legacy),TemporaryDirectory() as tmp,patch.dict(os.environ,CORRECTION_RESUME='probe'):
                path=Path(tmp)/'recover'
                path.mkdir()
                clocks=dict(seconds=25.,optimizer_s=2.)
                q['rows']=[clocks]
                m=dict(file='4096.pt',steps=4096,semantics=compatibility()['legacy'])
                if not legacy:
                    q['clocks']=clocks
                    m.update(semantics=semantics(),writer=writer())
                torch.save(q,path/m['file'])
                save(path/'4096.json',dict(m,sha=checksum(path/m['file'])))
                vec=probe.DummyVecEnv([lambda i=i:probe.Lesson('biped',probe.card('spring')['cfg'],84112,i,'randomized',
                     choices=probe.courses('biped',3)) for i in range(8)])
                learner=probe.PPO('MlpPolicy',vec,seed=84112,**probe.SETTINGS)
                elapsed=[]
                learn(learner,4096,path.parent,[],lambda wall,worker:elapsed.append((wall,worker)))
                self.assertEqual(elapsed,[(25.,2.)])
                vec.close()
