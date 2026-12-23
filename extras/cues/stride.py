"""Small matched kinematics study. Replay cues or motors from another start as a diagnostic."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import numpy as np
import torch

from academy.analysis import save
from cues import testbed as t, single

FOLDER = t.RECORD/"case"


def export(path,folder=FOLDER):
    d = torch.load(path,map_location="cpu",weights_only=True)
    data = {k:d[k].numpy() for k in t.KEYS}
    with (folder/"runner.npz").open("xb") as f:
        np.savez_compressed(f,**data)


def runner(temp,folder=FOLDER):
    path = Path(temp)/"coach.pt"
    with np.load(folder/"runner.npz",allow_pickle=False) as f:
        w = {k:torch.from_numpy(f[k]) for k in t.KEYS}
    torch.save(w,path)
    assert t.identity(path)==t.load(folder/"first"/"receipt.json")["parents"][0]["mean"]
    return path


def replay(key,source,act,motors):
    # Keep the clock and proprioception live while replacing all cue channels.
    # In the motor control bypass the policy entirely. Never pad missing actions.
    e = t.scene("flat12",key)
    for obs,motor in zip(source.obs,source.actions,strict=True):
        z = t.input_at(e,"flat12",0)
        z[22:] = obs[22:]
        e.advance(motor if motors else act(z))
        if e.stop:
            break
    q = e.trace[:e.t*4+1]
    f = t.first((q[:,1]<=.8)|(q[:,1]>=2.)|(abs(q[:,2])>=1.))
    if f>=0:
        q = q[:f+1]
    return q


def motion(case,key):
    base,shown = case["flat12"],case["cue12"]
    i = shown.row["first"]
    assert i>0
    start = 4*i
    n = min(len(shown.actions),len(base.actions))
    first = t.first((shown.actions[:n]!=base.actions[:n]).any(axis=1))
    assert first>=i
    t.same_prefix(base,shown,start)
    a = dict(key=key,cue_s=i*.008,cue_x=shown.poses[start,0],first_change_s=first*.008,
             max_action_diff=np.abs(shown.actions[i]-base.actions[i]).max())
    for label,track in (("flat",base),("seen",shown)):
        q = track.poses
        axes,clear,feet,_ = t.geometry(q)
        j = t.first(q[:,0]>=6.)
        assert j>start and q[j,0]<6.04
        lead = axes[j,[3,6],:,0].mean(axis=1)
        # Common spatial region from first reading through one metre after the bar
        # or the earlier collapse. First passage at x=6 is in both trajectories.
        end = t.first(q[:,0]>=7.)
        end = end+1 if end>=0 else len(q)
        flying = (clear[start:end]>=.015).astype(int)
        delta = np.diff(np.r_[0,flying,0])
        bouts = np.flatnonzero(delta<0)-np.flatnonzero(delta>0)
        before = feet[:j]
        last = [t.first(mask[::-1]) for mask in before.T]
        info = dict(cross_s=j*.002,cross_height=q[j,1],pitch=q[j,2],
                    foot_spread=abs(lead[0]-lead[1]),foot0_leads=int(lead[0]>lead[1]),
                    cross_gap=clear[j],last_foot=int(np.argmin(last)),flight_ms=2*max(bouts,default=0),
                    contact_ms=2*int(feet[start:end].any(axis=1).sum()),
                    peak=q[start:end,1].max(),end_x=q[end-1,0],
                    at_flat_fall=q[base.row["stop"],1])
        assert min(last)>=0
        a.update({label+"_"+k:v for k,v in info.items()})
    return a


def compare(path):
    act = t.actor(path)
    index = {
        (int(r["key"]),r["mode"]):r for r in single.c.inspect(FOLDER/"first")}
    trials,record = {},[]
    for k in t.KEYS24:
        case = {m:t.integrate(path,k,m) for m in ("flat12","cue12")}
        for m,trial in case.items():
            assert all(index[k,m][name]==trial.row[name] for name in ("poses","actions","inputs"))
        record.append(motion(case,k))
        trials[k] = case["cue12"]
    tape = []
    for n,k in enumerate(t.KEYS24):
        own = trials[k]
        d = t.KEYS24[(n+6)%24]
        donor = trials[d]
        assert own.bars==donor.bars and not np.array_equal(donor.poses[0],own.poses[0])
        for motors in (False,True):
            if n==0:
                np.testing.assert_array_equal(replay(k,own,act,motors),own.poses)
            q = replay(k,donor,act,motors)
            # Compare within the common time available, including failures for both.
            horizon = min(4000,len(donor.actions)*4)
            def reached(poses,x):
                a = poses[:horizon+1]
                return int(np.any((a[:,0]>=x)&(a[:,1]>.8)&(a[:,1]<2.)&(abs(a[:,2])<1.)))
            tape.append(dict(key=k,other=d,signal="motors" if motors else "cues",limit=horizon,
                             stop=len(q)-1,metres=q[-1,0],live16=reached(own.poses,16),
                             donor16=reached(q,16),live24=reached(own.poses,24),donor24=reached(q,24),
                             trace=t.digest(q)))
    return record,tape


def main():
    p = ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    if args.export:
        export(t.raw(Path(os.environ["OLYMPICS_MEMORY_EXTRAS"])/"results/memory","coach",4101))
    with TemporaryDirectory() as d:
        records = compare(runner(d))
        for name,rows in zip(("motion","substitution"),records,strict=True):
            path = FOLDER/f"{name}.csv"
            target = path if args.write else Path(d)/path.name
            assert not target.exists()
            save(target,rows)
            assert target.read_bytes()==path.read_bytes()
        for mode in ("cues","motors"):
            cols = ("live16","donor16","live24","donor24")
            print(mode,*[sum(x[c] for x in records[1] if x["signal"]==mode) for c in cols])


if __name__=="__main__":
    main()
