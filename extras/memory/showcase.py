"""A preassigned classroom test of the same athletes at four ages, followed by the race."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import torch

from academy import cinema as c, match_art as art
from academy.cinema import COLD, MINT, audience, chip, colors, gold, navy, text, white
from academy.exam import trial
from academy.train import sha
from arena_runtime.registry import Registry
from arena_runtime.graphics import fill, pill
from lens_extra import slash
from memory import display, library as lib, recall as game

SEED = 4101
AGES = (4,28,64,128)
LESSONS = (
    (4,"stand","The first lesson ends. All three policies are identical."),
    (28,"run","After running lessons, who can stay upright for eight seconds?"),
    (28,"stand","Same checkpoints. Change just the request."),
    (64,"stand","After the jumping lessons, ask them to stand again."),
    (128,"stand","Graduation    /    Who still remembers lesson one?"),
    (128,"recover","Keep the same request. Add a surprise push."),
    (128,"run","Can a graduate switch from staying still to running?"),
    (128,"race","New opponents    /    Direct and Progressive challenge Coach."),
)


@contextmanager
def source(root,early):
    if root is None:
        if early:
            raise ValueError("The early preview needs the raw checkpoints")
        yield lib.LIBRARY
        return
    with TemporaryDirectory() as parent:
        path = Path(parent)
        files = {}
        for u,task,_ in LESSONS:
            age = min(u,64) if early else u
            for method in game.GROUPS[int(task=="race")]:
                d = lib.extension.directory(root,method)/f"{method}-{SEED}"
                model = d/f"{age*3}.pt"
                evidence = sha(model)
                if not early:
                    assert json.loads((d/"complete.json").read_text())["marks"][str(age*3)]==evidence
                files[method,age] = method,age,model,evidence
        entries = lib.write_one(path,SEED,list(files.values()))
        (path/"manifest.json").write_text(json.dumps(dict(group="memory",version="arena-1",entries=entries)))
        yield path


def capture(spec,folder):
    roster = Registry(folder)
    index = lib.sections(folder)
    exams = []
    for rank,(age,task,message) in enumerate(spec):
        group = game.GROUPS[int(task=="race")]
        card = game.Test(seed=SEED,key=game.DEFAULT,unit=age,arms=group,task=task)
        heat = game.event(card,roster)
        heat.finish()
        proof = game.record(card,roster,heat)
        # Compare actor means independently of the packaging or compression of the archive.
        proof["actors"] = [index[arm,SEED,age]["mean_sha256"] for arm in group]
        with lib.unpack(folder,index,group,SEED,[age]) as paths:
            for arm,lane in zip(group,heat.lanes,strict=True):
                row,bars,sim = trial(paths[arm,age],task,card.key)
                assert row==lane.result and bars==lane.bars
                np.testing.assert_array_equal(sim.trace[:row["stop"]+1],lane.poses)
        if rank==0:
            assert len(set(proof["actors"]))==1
            assert len({row["trace"] for row in proof["lanes"]})==1
        exams.append((card,heat,message,proof))
    return exams


def hurdles(im,card,heat,t):
    for j,(lane,b,tint) in enumerate(zip(heat.lanes,art.BASES[3],colors,strict=True)):
        tick = min(t,lane.stop)
        hits = {k for k,u in lane.body.contacts if u<=tick}
        end = tick==lane.stop
        if end:
            hits.update(k for k,v in enumerate(lane.bars) if v["hit"]>=0)
        q = lane.poses[tick]
        x = (q[0]-art.LEFT)*art.M
        art.show_course(im,lane.body.bars,hits,art.LEFT,b,art.M,x)
        fill(im,24,b-143,285,130,navy)
        fill(im,24,b-143,6,130,tint)
        text(im,card.field[j],52,b-111,31,tint,face="BlackItalic",width=227)
        text(im,f"{q[0]:z.2f} m",52,b-75,28,white,face="Black")
        verdict = art.outcome(lane.result) if end else "Contact" if hits else "In play"
        color = (MINT if lane.result["success"] else gold) if end else COLD
        text(im,verdict,52,b-39,22,color,face="Black",width=230)
        art.draw_body(im,"walk",art.centres(q[None])[0,:,::-1,:],q[0],0.,x,b,art.M,tint,tick*.002)
    fill(im,0,980,1920,100,navy)
    pill(im,"24 m in 12 s    /    Three legal jumps    /    Heights in cm",392,174,1136,68,navy,white,29)


def samples(heat,task):
    end = heat.tick
    if task=="recover":
        cue = heat.lanes[0].body.push_t*4
        start,stop = max(0,cue-86),min(end,cue+215)
        if start<end:
            return [(t,10) for t in range(0,start,10)]+[(t,2) for t in range(start,stop,2)]+[
                (t,10) for t in range(stop,end,10)]+[(end,10)]
    speed = 20 if task=="run" else 10
    return [(t,speed) for t in range(0,end,speed)]+[(end,10)]


class LessonOne:
    name = "Remember_Lesson_One"
    pilot = False

    def __init__(self,folder,early=False):
        self.early = early
        self.bg = c.fade(c.stadium(3))
        self.stills = [54]
        self.beats = [(0,"intro")]
        spec = [(min(a,64) if early else a,t,s) for a,t,s in LESSONS]
        games = capture(spec,folder)
        self.evidence = dict(seed=SEED,reset=game.DEFAULT,preassigned=True,rehearsal=early,
                             source=sha(Path(__file__)),games=[proof for _,_,_,proof in games])
        self.parts = []
        n = 284
        for i,(test,heat,note,proof) in enumerate(games):
            frames = samples(heat,test.task)
            self.beats.append((n,"go" if test.task in ("run","race") else "tick"))
            if test.task=="recover":
                when = heat.lanes[0].body.push_t*4
                if when<heat.tick:
                    trigger = next(j for j,(k,_) in enumerate(frames) if k>=when)
                    self.beats.append((n+trigger,3))
                    self.stills.append(n+trigger+6)
                else:
                    self.stills.append(n+len(frames)//2)
            elif test.task in ("run","race"):
                self.stills.append(n+len(frames)//2)
            else:
                self.stills.append(n+len(frames)+30)
            stop = n+len(frames)
            self.parts.append(dict(test=test,heat=heat,note=note,first=n,stop=stop,frames=frames))
            self.beats.append((stop,1))
            n = stop+(93 if test.task=="race" else 61)
        self.outro = n
        self.total = n+314
        self.stills.append(n+199)
        self.beats.append((n,"end"))

    def slate(self,end):
        im = self.bg.copy()
        chip(im,f"DEVELOPMENT    /    SEED {SEED}    /    START {game.DEFAULT}",70,59,935,gold,navy,26)
        if end:
            text(im,"The standing test",90,209,78,white,face="BlackItalic")
            text(im,"Same start, same command, same three athletes.",
                 94,329,39,COLD,face="Bold",width=1680)
            for j,age in enumerate((4,28,64,64) if self.early else AGES):
                text(im,"Unit "+str(age),678+j*325,440,32,white,.5,"Black")
            tests = [p["heat"] for p in self.parts if p["test"].task=="stand"]
            for i,tint in enumerate(colors):
                y = 542+121*i
                text(im,self.parts[0]["test"].field[i],101,y,43,tint,face="BlackItalic")
                for j,heat in enumerate(tests):
                    lane = heat.lanes[i]
                    ok = bool(lane.result["success"])
                    pill(im,display.ruling(lane),530+325*j,y-38,294,76,navy,MINT if ok else gold,25)
            text(im,"A pass requires the last 0.4 s in the zone, upright and nearly still.",
                 95,897,34,COLD,face="Bold",width=1700)
            audience(im,"This is one paired start. The experiment compares all 16 training seeds.")
            return im
        text(im,"Can a runner forget how to stop?",87,207,77,white,face="BlackItalic",width=1724)
        text(im,"Every athlete learns to balance first. Then come running, jumps and hurdles.",
             92,331,39,COLD,face="Bold",width=1700)
        for i,(actor,note) in enumerate((("Plain","Keep practising new skills with PPO."),
                                         ("Coach","Also match the first balance policy on saved poses."),
                                         ("Recent","Match the latest policy on those same poses."))):
            y = 437+142*i
            slash(im,71,y,1784,116,navy,35)
            slash(im,71,y,51,116,colors[i],35)
            text(im,actor,167,y+58,42,colors[i],face="BlackItalic")
            text(im,note,483,y+58,37,white,face="Bold",width=1276)
        audience(im,"Who will still be able to stand after 12.6 million decisions?")
        return im

    def frame(self,i):
        if i<self.parts[0]["first"] or i>=self.outro:
            im = self.slate(i>=self.outro)
        else:
            p = next(seg for seg in reversed(self.parts) if seg["first"]<=i)
            card,heat = p["test"],p["heat"]
            t,rate = p["frames"][min(i,p["stop"]-1)-p["first"]]
            if card.task=="race":
                im = art.course(3).copy()
                hurdles(im,card,heat,t)
            else:
                im = display.background().copy()
                display.field(im,heat.lanes,t,card.field,card.task)
            chip(im,f"UNIT  {card.unit}  /  128",750,33,303,white,navy,25)
            chip(im,card.title,1068,33,456,gold,navy,24)
            c.clock(im,t,"END" if i>=p["stop"] else {20:"2×",10:"1×",2:"0.2×"}[rate])
            audience(im,p["note"])
        if self.early:
            fill(im,0,958,1920,122,navy)
            audience(im,"Technical preview    /    Latest checkpoint capped at unit 64")
        return im


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--source",type=Path)
    p.add_argument("--rehearse",action="store_true")
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--copy",type=Path)
    args = p.parse_args()
    if args.rehearse and (not args.preview or args.verify or args.copy):
        p.error("Only stills can be made from the capped preview")
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    with source(args.source,args.rehearse) as library:
        film = LessonOne(library,args.rehearse)
    if args.verify:
        c.verify_film(film,args.dest)
    elif args.gpu or args.copy:
        if os.environ.get("OLYMPICS_RIVAL_EXTRAS"):
            sys.path.append(str(Path(os.environ["OLYMPICS_RIVAL_EXTRAS"]).resolve()))
        from rival import production
        if args.copy:
            production.compressed(film,args.dest,args.copy,args.gpu)
        else:
            production.make(film,args.dest,args.gpu,args.preview)
    else:
        args.dest.mkdir(parents=True,exist_ok=False)
        c.output(film,args.dest,args.preview)
        if not args.preview:
            c.verify_film(film,args.dest)
