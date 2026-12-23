"""Compare Leap's learned and frozen coefficients against the archived parent."""
import argparse
from pathlib import Path

import numpy as np
import torch

from athlete_audit.benchmark import (ARCHIVE, CLASSROOM, CONFIRM, Lane, Run, actor,
                                     put, read, reader, sha)
from tier1.lane import schedule


def check(folder):
    card = read(CLASSROOM/"roster.json")["runners"]["walkSecond"]
    path = CLASSROOM/card["file"]
    parent = ARCHIVE/"horizon/fast/256.pt"
    cfg = read(parent.parent/"config.json")["cfg"]
    leap = card["cfg"]
    frozen = Run(leap).reference_width
    assert Run(cfg).observation_space.shape == (frozen,)
    filenames = {"Leap":path, "parent":parent, "stage_initial":ARCHIVE/"allowance/room0/0.pt",
                 "stage_final":ARCHIVE/"allowance/room0/1664.pt"}
    tensors = {label:torch.load(p,weights_only=True,map_location="cpu") for label,p in filenames.items()}
    original = tensors["Leap"]
    index = "mlp_extractor.policy_net.0.weight"
    frozen_matches = {}
    for label, model in tensors.items():
        keys = [k for k in model if k.startswith(("mlp_extractor.policy_net.","action_net."))]
        frozen_matches[label] = all(torch.equal(model[k][:,:frozen],original[k][:,:frozen])
                                    if k==index else torch.equal(model[k],original[k]) for k in keys)
    assert all(frozen_matches.values())
    # Evaluate both functions at identical visited states. Match the clock
    # floor explicitly, then compare with the parent's original clock.
    e = Lane("biped")
    action = {label:actor(p) for label,p in filenames.items()}
    eq = {label:0 for label in ("parent_floor","parent_native","stage_final")}
    gap = {label:0. for label in eq}
    calls = 0
    learner = {"body":"biped","view":"","schema":"legacy"}
    try:
        for k in CONFIRM[:12]:
            tape,_,_ = schedule("biped",k,"earth")
            e.reset(options={"tape":tape,"key":k})
            s = {}
            for label, recipe in (("Leap",leap),("parent_floor",dict(cfg,clock_floor=leap["clock_floor"])),
                                  ("parent_native",cfg)):
                s[label],_ = reader(dict(learner,recipe=recipe),e,20,running=True)
            while not (e.fallen or e.t==e.n):
                x=s["Leap"]()
                assert not np.any(x[frozen:]),(k,e.t)
                a=action["Leap"](x)
                for label,b in (("stage_final",action["stage_final"](x)),
                                ("parent_floor",action["parent"](s["parent_floor"]())),
                                ("parent_native",action["parent"](s["parent_native"]()))):
                    eq[label]+=int(np.array_equal(b,a))
                    gap[label]=max(gap[label],float(np.max(np.abs(b-a))))
                calls+=1
                e.step(a)
    finally:
        e.close()
    doc=dict(frozen_channels=frozen,leap_channels=original[index].shape[1],
             frozen_matches=frozen_matches,calls=calls,equal_actions=eq,max_abs_action_delta=gap,
             correction_change=float((tensors["stage_final"][index][:,frozen:]-original[index][:,frozen:]).abs().max()),
             actor_hashes={name:sha(p) for name,p in filenames.items()},
             leap_recipe=leap,parent_recipe=cfg)
    put(folder/"leap-ancestry.json",doc)
    print({k:doc[k] for k in ("frozen_channels","leap_channels","calls","equal_actions",
                             "max_abs_action_delta","correction_change")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    check(p.parse_args().folder)
