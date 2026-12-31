"""Publish complete classroom snapshots as the upstream campaigns finish.

The queue and the player are independent of this observer. A failed check
never stops the simulation or the training services.
"""

import os
import subprocess
import sys
import time
import traceback

from . import audit, portable, server
from . import store as s


def browser(name, *args, candidate=None):
    env = {**os.environ, "NODE_PATH": str(s.LOCAL / "node_modules")}
    if candidate is not None:
        env["POP_CANDIDATE"] = str(candidate)
    subprocess.run(
        [env.get("POP_NODE", "node"), s.HERE / name, *args], env=env, check=True, timeout=1500
    )


def update():
    ready = {q["key"] for q in server.listings()["lists"] if q["size"] == q["ready"]}
    checks = s.LOCAL / "checks"

    def test(name):
        if not (checks / f"{name}.json").exists():
            browser("check.cjs", name)

    if {"walkernominal", "gap11.75", "gap13.0", "gap13.5", "gap13.75", "width1ordinary"} <= ready:
        test("core")
    if {"memAcademy", "pophurdles2", "repeat4"} <= ready and (checks / "core.json").is_file():
        test("field")
        if not (s.LOCAL / "scale").exists():
            audit.validate()
            s.atomic(s.LOCAL / "scale", str(time.time()).encode())
    if {"repeat40", "careercloud"} <= ready:
        test("scale")
    if not (s.LOCAL / "scale").is_file():
        return
    metrics = s.read(s.LOCAL / "metrics.json")
    complete = all("III" + n in metrics for n in ("1", "2"))
    if complete and "width2hard" in ready:
        test("matrix")
    phase = "matrix" if complete else "interim"
    marker = checks / ("release-" + phase + ".json")
    out = s.LOCAL / "Population Arena.html"
    if (
        not marker.is_file() or not out.exists() or s.read(marker)["bytes"] != out.stat().st_size
    ) and portable.REQUIRED <= ready:
        audit.validate()
        # Leave the last rehearsed copy usable until the new one passes offline QA.
        candidate = s.LOCAL / ".staged-arena.html"
        portable.edition(candidate)
        browser("check.cjs", "portable", candidate=candidate)
        candidate.replace(out)
        s.atomic(
            marker,
            s.dump(
                dict(
                    at=time.time(),
                    bytes=out.stat().st_size,
                    study=phase,
                    sha=__import__("hashlib").sha256(out.read_bytes()).hexdigest(),
                )
            ).encode(),
        )
    if (s.LOCAL / "Population Arena.html").exists():
        for name in ("Spacing", "Evolution", "Critics", "Population"):
            if not (s.LOCAL / "films" / f"{name}.json").is_file():
                browser("film.cjs", name)
    return marker.is_file() and complete and (checks / "scale.json").exists()


if __name__ == "__main__":
    attempts = 0
    while True:
        try:
            if s.safe() and update():
                print("Final release checked.")
                break
            attempts = 0
        except Exception:
            traceback.print_exc()
            attempts += 1
            if attempts >= 3:
                raise
        if "--once" in sys.argv:
            break
        time.sleep(120)
