"""Synchronize heterogeneous native clocks. Never integrate beyond a pending intervention."""
from dataclasses import asdict
from datetime import datetime,UTC
from pathlib import Path
import json
import math
import os
import tempfile
import numpy as np
import mujoco
import torch

from arena_runtime.engine import Lane
from arena_runtime.registry import OUT,ROOT,Registry
from arena_runtime.settings import Physics,Ticket,winners,integer
from extra_meet import plain
from practice import sha
from running import CAT_XML,WALK_XML

FRAME = 20
VERSION = "live-arena-1"


def files():
    paths = [CAT_XML,WALK_XML,ROOT/"live/models/swimmer.xml",ROOT/"running.py",ROOT/"aquatics.py",
             ROOT/"live/actors.py",ROOT/"live/pilots.py",ROOT/"live/meet.py",ROOT/"measure.py"]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


class Race:
    def __init__(self,ticket,registry=None):
        self.registry = registry or Registry()
        self.ticket = ticket.check(self.registry)
        self.lanes = [Lane(ticket,self.registry[n]) for n in ticket.names]
        self.quantum = math.lcm(FRAME,*(l.period for l in self.lanes))
        self.plan = ticket.schedule()
        assert all(t%self.quantum==0 for t,_ in self.plan)
        self.ms = self.push = self.until = 0
        self.manual = self.active = self.last = None
        self.requests = []
        self.committed = []
        self.done = False
        self.refresh()

    def refresh(self):
        """Deliver an event only when every active controller is exactly at its boundary."""
        t = self.ms
        if t%self.quantum:
            return
        auto = next(level for k,level in reversed(self.plan) if k<=t)
        pending = self.requests[len(self.committed):]
        for r in pending:
            if r["effective"]>t:
                break
            assert t==r["effective"]
            if r["push"]:
                self.push,self.until = r["push"],t+200
            else:
                self.manual = Physics(**r["override"]) if r["override"] is not None else None
            self.committed.append(r)
        if self.until<=t:
            self.push = 0
        settings = self.manual or auto
        warning = () if self.manual else tuple((k,p.world) for k,p in self.plan if k>t)
        state = (settings,warning,self.push)
        if self.last==state:
            return
        self.active,self.last = settings,state
        for lane in self.lanes:
            assert lane.done or lane.ms==t
            lane.change(*state)

    def intervene(self,override=None,push=0):
        """Manual settings persist until replaced or released. A push lasts exactly 200 ms."""
        if self.done:
            raise ValueError("Start a new race to intervene")
        integer("force",push,-300,300)
        if push and (override is not None or self.ticket.pool):
            raise ValueError("Pick one ground push or a world change")
        if override is not None:
            if not isinstance(override,Physics):
                raise ValueError("Invalid world change")
            override.valid(self.ticket.pool)
        effective = ((self.ms+self.quantum-1)//self.quantum)*self.quantum
        if effective>=self.ticket.end:
            raise ValueError("No decision boundary left")
        r = dict(asked=self.ms,effective=effective,override=asdict(override) if override else None,push=push)
        self.requests.append(r)
        self.refresh()
        return effective

    @property
    def pending(self):
        return self.requests[len(self.committed):]

    def next_frame(self):
        if self.done:
            return
        target = self.ms+FRAME
        # At most one native action straddles a video frame. Each lane records all
        # its real physics poses. A common decision boundary never straddles an action.
        for l in self.lanes:
            l.advance(target)
            assert l.done or target<=l.ms<target+l.period
        self.ms = target
        self.done = all(l.done and l.ms<=target for l in self.lanes)
        if not self.done:
            assert target<self.ticket.end
            self.refresh()

    def advance(self,target):
        integer("clock",target,self.ms,self.ticket.end)
        if target%FRAME:
            raise ValueError("Use a 20 ms display boundary")
        while self.ms<target and not self.done:
            self.next_frame()

    def finish(self):
        self.advance(self.ticket.end)
        return self.receipt()

    def receipt(self):
        if not self.done:
            raise ValueError("Race still in progress")
        rows = [lane.result() for lane in self.lanes]
        return plain(dict(version=VERSION,scope="development exhibition",ticket=asdict(self.ticket),
                    layout=self.ticket.course(),events=self.requests,applied=len(self.committed),end=self.ms,
                    quantum=self.quantum,steps=FRAME,lanes=rows,winners=winners(rows),files=files(),
                    simulator=mujoco.__version__,torch=torch.__version__,numpy=np.__version__))


def save(race,folder=OUT/"receipts"):
    """Publish a complete new receipt without replacing a prior race."""
    doc = race.receipt()
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    name = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%fZ")
    target = folder/f"{name}-{race.ticket.key}.json"
    with tempfile.NamedTemporaryFile(dir=folder,mode="w",delete=False) as temp:
        json.dump(doc,temp,allow_nan=False,indent=2)
        temp.write("\n")
    try:
        os.link(temp.name,target)
    finally:
        os.unlink(temp.name)
    return target


def rerun(receipt,registry=None):
    """Reintegrate a complete race from initial settings and interventions only."""
    if receipt["version"]!=VERSION or receipt["files"]!=files():
        raise ValueError("Different model, code or receipt version")
    race = Race(Ticket(**receipt["ticket"]),registry)
    for actual,record in zip(race.lanes,receipt["lanes"],strict=True):
        if actual.entry.fingerprint!=record["controller"]:
            raise ValueError("Changed athlete")
    for event in receipt["events"]:
        race.advance(event["asked"])
        level = Physics(**event["override"]) if event["override"] is not None else None
        when = race.intervene(level,event["push"])
        if when!=event["effective"]:
            raise ValueError("Mismatched intervention time")
    actual = race.finish()
    if actual!=receipt:
        fields = [k for k in set(actual)|set(receipt) if actual.get(k)!=receipt.get(k)]
        raise ValueError("Replay differs in "+", ".join(sorted(fields)))
    return race


def read_receipt(file):
    """Accept a saved race or the receipt embedded in a film's provenance file."""
    record = json.loads(Path(file).read_text())
    if not isinstance(record,dict):
        raise ValueError("Expected a race receipt")
    if isinstance(record.get("data"),dict) and "receipt" in record["data"]:
        record = record["data"]["receipt"]
    if not isinstance(record,dict) or record.get("version") != VERSION:
        raise ValueError("Unknown receipt version")
    return record
