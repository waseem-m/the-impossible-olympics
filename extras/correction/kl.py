"""Same teacher.relay.raw and teacher.proximal.forward_kl without importing the
historical study's manifest (which deliberately rejects revised environments)."""
import torch
from torch.nn.functional import linear
from academy.export import KEYS

def forward_kl(guide,student,x,log_sigma):
    with torch.no_grad():
        target=x
        for i in (0,2,4):
            target=linear(target,guide[KEYS[i]],guide[KEYS[i+1]])
            if i<4:
                target=target.tanh()
    d=2.*(guide["log_std"]-log_sigma)
    bias=(student-target)*(-log_sigma).exp()
    return .5*(torch.expm1(d)-d+bias.square()).sum(-1)
