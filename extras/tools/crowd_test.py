"""Interactive exhibition tests including replay proof, cue limits and mouse control."""
import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import cv2 as cv
import numpy as np

from extra_meet import Ticket, entrant, replay
from extra_play import Studio
from crowd_call import eligible, Vote, verify_votes, hidden, DISCLOSURE, TRIGGER
from practice import ROOT, sha


def demo():
    runners = {}
    lineup = {
        "cat": ("Blitz", "flying/gauge/384", "finish/repeat/128"),
        "walk": ("Walker", "order/walkshuffle1/384", "cadence/nearCost/1152"),
    }
    for task, sources in lineup.items():
        for i, src in enumerate(sources):
            name = (("Blitz", "Gauge", "Vault") if task == "cat" else ("Stride", "Hop", "Spring"))[i]
            runners[name] = entrant(name, ("Flat", "Height", "Race")[i], task, src)
    return dict(runners=runners, lab=dict(cat="Gauge", walk="Hop"),
                events=dict(cat=["Blitz", "Gauge", "Vault"], walk=["Stride", "Hop", "Spring"]))


def test(preview=False):
    cv.setNumThreads(1)
    for t in (Ticket("pool"), Ticket("cat", seconds=40), Ticket("moon")):
        assert not eligible(t)
        try:
            Vote(t)
        except ValueError:
            pass
        else:
            raise AssertionError(t)
    shots = ROOT/"logs"/("audience-pre" if preview else "audience")
    shots.mkdir(exist_ok=True, parents=True)
    scope = patch("extra_meet.manifest", return_value=demo()) if preview else nullcontext()
    checks = count = 0
    delays = []
    with scope, TemporaryDirectory() as temp:
        for task in ("cat", "walk"):
            for lab in range(4):
                ticket = Ticket(task, lab=lab, first_x=10.5, key=81001)
                path = Path(temp)/(task+str(lab))
                st = Studio(ticket, logdir=path)
                st.key("y")
                assert st.audience and st.vote
                def still(name):
                    pic = st.frame()
                    assert pic.shape == (1080,1920,3)
                    assert cv.imwrite(str(shots/f"{task}-{lab}-{name}.jpg"), pic)
                if lab == 0:
                    still("ready")
                    st.key("?")
                    still("help")
                    st.key("/")
                st.key("space")
                st.key("space")
                while not st.match.finished:
                    st.advance(20.)
                    if not st.vote.waiting:
                        break
                    vote = st.vote
                    assert not st.match.finished and st.phase == "paused"
                    assert hidden(st.match, vote.queue[0])
                    assert DISCLOSURE < vote.gap <= TRIGGER
                    t, i = st.clock, vote.queue[0]
                    assert t == st.match.decisions*st.match.dt
                    st.key(".")
                    st.key("h")
                    st.key("down")
                    assert st.vote.selected == 39
                    st.click(920, 245)
                    assert st.vote.selected == 12
                    st.key("up")
                    st.advance(10.)
                    assert st.vote.selected == 13 and st.clock == t
                    if not i:
                        st.key("h")
                        still("vote")
                    st.key("lhm"[i%3])
                    if lab:
                        st.key("m")
                        st.key("up")
                    cm = vote.selected
                    at = monotonic()
                    st.click(1650,257)
                    delays.append(monotonic()-at)
                    assert st.phase == "race" and st.clock == t and not st.vote.waiting
                    assert len(vote.history) > 0 and vote.history[-1]["cm"] == cm
                    for j,lane in enumerate(st.match.lanes):
                        if not lab:
                            assert round(lane.mask[i][1]*100) == cm
                        else:
                            expected = 40 if lab == 3 else (12, cm, 40)[j]
                            cue = ((40, cm, 12) if lab == 2 else (12, cm, 40))[j]
                            assert round(lane.mask[i][1]*100) == expected
                            assert round(lane.e.cue*100) == cue
                    if not i:
                        st.advance(.06)
                        still("locked")
                assert st.phase == "results"
                raw = next(path.glob("*.json"))
                data = json.loads(raw.read_text())
                proof = json.loads(raw.with_suffix(".votes").read_text())
                assert proof["race_sha256"] == sha(raw)
                assert data == st.match.record()
                assert len(proof["votes"]) == (1 if lab else len(st.vote.history)) > 0
                n = verify_votes(data, proof)
                assert n == len(proof["votes"])
                if task == "cat" and not lab:
                    assert n == 7
                if lab == 3:
                    wrong = copy.deepcopy(proof)
                    wrong["votes"][0]["gap_m"] = 5.6
                    try:
                        verify_votes(data, wrong)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("Changed proof accepted")
                st.key("r")
                assert st.replaying and st.verified and st.vote is None
                st.advance(20.)
                assert st.match.record() == data
                st.close()
                print(task, lab, n, "choices regenerated", flush=True)
                checks += 1
                count += n
    print(checks, "races", count, "choices. Median/max verification delay, seconds",
          round(float(np.median(delays)), 3), round(max(delays),3), flush=True)
    if not preview:
        (ROOT/"figures").mkdir(exist_ok=True)
        pic=cv.imread(str(shots/"walk-0-vote.jpg"))
        assert cv.imwrite(str(ROOT/"figures/audience.jpg"),pic)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    test(p.parse_args().preview)
