"""Resolve byte-identical models by hash. The public roster has no archive dependency."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import shutil

from tier1.common import HERE, SEEDS, CORE, FORK, read, sha
from tier1.obstacles import ENTRANT, source_actor, card
from tier1.refinement import recovery_source, PUPILS, PRACTICE, RECOVERY
from tier1.rivals import group

HOME = HERE/"entrants"
FIRST = 69000001


@dataclass(frozen=True)
class File:
    body: str
    study: str
    seed: int
    name: str
    path: Path
    digest: str
    cfg: dict

    def public(self):
        return dict(body=self.body, study=self.study, seed=self.seed, name=self.name,
                    digest=self.digest, location=self.path.relative_to(HERE.parent).as_posix())


def available(study, body):
    if study == "sd1":
        assert body == "cat"
        return PUPILS
    if study == "living":
        return group(body)
    assert study == "running"
    return SEEDS[body]


def config(study, body):
    if study == "sd1":
        return read(HERE/"parents/sd1/config.json")["cfg"]
    if study == "living":
        return card(ENTRANT[body])["cfg"]
    return {}


def records(study, body):
    """Packaging only. Resolve through the closed examiner and check its receipt."""
    from tier1.examine import resolve
    from tier1 import rivals, sprint
    for s in available(study, body):
        if study == "running":
            parent = sprint.parent(body, s)
            yield "choice", s, read(sprint.directory(body, s)/"choice/selection.json")["chosen"]
            for m in (*CORE, *(FORK if parent else ())):
                yield m, s, sprint.checkpoint(body, m, s)
            if parent:
                yield "parent", s, parent
                for field in ("state", "clock"):
                    yield field, s, rivals.opponent(body, s, field)
        else:
            for name in (PRACTICE if study == "living" else RECOVERY):
                yield name, s, resolve(body, name, s)[1]
            if study == "living":
                yield "layout", s, rivals.opponent(body, s, "layout")


def deliver(study, body):
    """Only frozen actor/critic tensors plus the typed deployment metadata."""
    from tier1.readout import HOME as evidence, unpack
    cohort = body+"-"+study
    data = unpack(evidence/"scores", cohort)
    directory = HOME/cohort
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {(r["seed"], r["arm"]): r.get("athlete", r.get("actor")) for r in data["records"]}
    out = {}
    for name, seed, file in records(study, body):
        ident = f"{seed}-{name}"
        if name == "choice":
            out[ident] = file
            continue
        rule = file.is_dir()
        fp = file/"policy.pt" if rule else file
        digest = sha(fp)
        if rule:
            lock = (data["lock"]["actors"][f"{seed}-rival"] if study == "living"
                    else data["opponent"][str(seed)]["lock"][name])
            assert lock == digest
            dest = directory/ident/"policy.pt"
            receipt = read(file/"done.json")
            assert receipt["weights"] == digest
            dest.parent.mkdir(exist_ok=True)
            text = json.dumps({k: receipt[k] for k in ("mode", "weights", "normal")}, indent=2)+"\n"
            dst = dest.with_name("done.json")
            if not dst.exists():
                dst.write_text(text)
            assert dst.read_text() == text
        else:
            assert hashes[seed, name] == digest
            if study == "running" and body == "cat" and name == "T1":
                dest = HERE/"parents"/f"earth-{seed}.pt"
                assert sha(dest) == digest
            elif name == "parent" and hashes[seed, "T6"] == digest:
                dest = directory/f"{seed}-T6.pt"
            else:
                dest = directory/(ident+".pt")
        if not dest.exists():
            shutil.copyfile(fp, dest)
        assert sha(dest) == digest
        out[ident] = (dest.relative_to(HERE).as_posix(), digest)
    if study == "sd1":
        early, late = recovery_source(read(evidence/"sd1-screen.json")["selected"])[1:]
        for name, fp in (("early", early), ("late", late)):
            assert sha(fp) == hashes[0, name]
            out["0-"+name] = (fp.relative_to(HERE).as_posix(), sha(fp))
    if study == "living":
        info = read(evidence/(body+"-calibration.json"))["selected"]
        assert info["parent"] == ENTRANT[body] and hashes[0, "parent"] == sha(source_actor(info["parent"]))
        out["index"] = info["index"]
    dest = directory/"manifest.json"
    text = json.dumps(out, sort_keys=True, indent=2)+"\n"
    if not dest.exists():
        dest.write_text(text)
    assert text == dest.read_text()
    print(cohort, len(hashes), "policy slots")


def manifest(study, body):
    return read(HOME/f"{body}-{study}"/"manifest.json")


def load(study, body, seed, name):
    assert seed in available(study, body)
    if study == "living" and name == "parent":
        path = source_actor(ENTRANT[body])
        return File(body, study, 0, name, path, sha(path), config(study, body))
    if study == "sd1" and name in ("early", "late"):
        seed = 0
    location, digest = manifest(study, body)[f"{seed}-{name}"]
    path = HERE/location
    assert path.resolve().is_relative_to(HERE)
    assert sha(path) == digest
    return File(body, study, seed, name, path, digest, config(study, body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohorts", nargs="+")
    for arg in p.parse_args().cohorts:
        body, study = arg.split("-")
        deliver(study, body)
