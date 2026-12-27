"""Offline compatibility test, using existing rollout observations and no training."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from finish_line import practice
from hpo import fit
from tier1.common import read, of_state
from . import core


def check():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        receipt = core.register(Path(tmp))
        assert len(receipt['archive'])==9
    hits = 0
    for p,(_,ws) in core.BLOCKS.items():
        for s in core.SEEDS:
            old = core.previous(p,s)
            for a in core.AGES:
                record = core.data.snapshot(old/f'policy-{a}.json',p)
                for stage in ('dev','validation'):
                    for n in (1,2):
                        i = core.old_id(p,s,a)
                        if core.source_for(i,record,stage,n):
                            core.verify_rows(core.OLD,stage,n,i,record)
                            hits+=1
        s = core.SEEDS[0]
        old = core.previous(p,s)
        packet = torch.load(old/f'state-{core.END}.pt',weights_only=False,map_location='cpu')
        assert packet['job_sha'] == fit.digest(core.spec(p,64,s))
        sample = torch.as_tensor(packet['obs'])
        draws = []
        for w in (64,*ws):
            with patch.object(fit,'make_environment',practice.environment):
                model = fit.create(core.spec(p,w,s))
            policy = model.policy
            assert not policy.optimizer.state
            assert of_state({k:v for k,v in policy.state_dict().items()
                             if k.startswith(fit.ACTOR_PREFIXES)})==read(old/'init.json')['actor']
            with torch.no_grad():
                draws.append(policy(sample)[0])
            params = sum(v.numel() for k,v in policy.state_dict().items() if not k.startswith(fit.ACTOR_PREFIXES))
            assert params==w*w+416*w+1
            model.env.close()
        assert all(torch.equal(draws[0],x) for x in draws[1:])
        print(p, 'equal initial actor and stochastic actions on saved observations', (64,*ws))
    print('Verified',hits,'available panel receipts and 63 checkpoint pairs')


if __name__=='__main__':
    check()
