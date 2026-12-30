"""Check archived T1 provenance and recover the early policy without retraining."""
import argparse
from pathlib import Path

import torch

from archive_store import artifacts
from earth_dx.experiment import (FIRST, MEASURE, block, origin, reference, score)
from tier1.common import of_state, read, save, sha, store_state
from tier1.train import initial


def controls(archive):
    root = artifacts("earth-dx-v1")
    for seed in FIRST:
        old, record = reference(archive, seed)
        before, now = read(old / "origin.json"), origin(seed)
        assert before["setup"] == dict(now["setup"], gamma=.99)
        assert before["versions"] == now["versions"]
        assert before["seed"] == seed and before["parent"] is None and before["arm"] == "T1"
        assert before["rounds"] == now["rounds"]
        m = initial("biped", "T1", seed)
        assert of_state(m.policy.state_dict()) == record["init"]
        m.env.close()
        path = block(old, MEASURE[0])
        resume = path / "resume.pt"
        receipt = read(path / "complete.json")
        assert receipt["epoch"] == MEASURE[0] and sha(resume) == receipt["files"]["resume.pt"]
        snap = torch.load(resume, weights_only=True, map_location="cpu")
        assert snap["step"] == MEASURE[0] and snap["origin"] == before
        assert snap["totals"] == receipt["totals"]
        target = root / "controls" / str(seed)
        policy = target / "early.pt"
        if not policy.exists():
            store_state(policy, snap["policy"])
        assert of_state(torch.load(policy, weights_only=True)) == of_state(snap["policy"])
        ages = {}
        for i in MEASURE:
            f = block(old, i)
            detail = read(f / "complete.json")
            assert detail["epoch"] == i
            actor = sha(policy) if i == MEASURE[0] else record["checkpoints"][str(i)]
            ages[str(i)] = dict(actor=actor, poses=detail["totals"]["poses"],
                                receipt=sha(f / "complete.json"))
        provenance = dict(ages=ages, init=record["init"], resume=sha(resume),
                          archive_origin=before, new_origin=now, done=sha(old / "done.json"))
        manifest = target / "manifest.json"
        if not manifest.exists():
            save(manifest, provenance)
        assert read(manifest) == provenance
        races = score(policy, target / "early.json", seed, MEASURE[0], "T1")
        print(seed, "mean metres", sum(r["metres"] for r in races)/len(races),
              "upright", sum(r["survive"] for r in races), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    controls(parser.parse_args().archive)
