"""Fixed engineering cost. No grades or tuning. 69,600 discounted/undiscounted motor draws."""
import numpy as np
from tier1.train import fit
from tier1.common import read, root, save, sha, stamp


def compare():
    path = root()/"mechanical-v2"
    path.mkdir(parents=True, exist_ok=False)
    receipts = {}
    for body, seed, n in (("cat", 101, 2), ("biped", 86201, 10)):
        once = fit(body, "T6", seed, path/body, pilot=n)
        restart = path/(body+"-interrupted")
        try:
            fit(body, "T6", seed, restart, pilot=n, cut=n//2)
        except InterruptedError as e:
            assert str(e) == "Deliberate checkpoint test"
        else:
            raise AssertionError("missing test interruption")
        twice = fit(body, "T6", seed, restart, pilot=n)
        for field in ("init", "final", "origin", "samples", "optimizer_steps"):
            assert once[field] == twice[field], field
        assert once["totals"]["poses"] == twice["totals"]["poses"]
        receipts[body] = dict(draws=once["samples"]*2,
                              full=sha(path/body/"done.json"), resumed=sha(restart/"done.json"),
                              tensor=once["final"], seconds=once["totals"]["elapsed_s"]+
                              twice["totals"]["elapsed_s"], equivalent=True)
        print(body, receipts[body], flush=True)
    save(path/"done.json", dict(verified=stamp(), receipts=receipts))


if __name__ == "__main__":
    compare()
