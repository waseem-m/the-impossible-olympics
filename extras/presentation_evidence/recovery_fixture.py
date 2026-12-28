"""Opt-in exact PPO resume proof for a separately accounted private process.

The operator provides a renewable, externally enforced spare-capacity grant.
Use the registered HPO checkout's extras first on PYTHONPATH and the project
interpreter. No entry point launches work. Temporary fixtures use a private
scratch directory. Nothing is written in the campaign or its dispatcher.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import recovery as r
from .safety import atomic, data, digest, require, sha


def prove(workspace, *, permit, compatibility):
    """Return a gate payload only after all four real families match bitwise."""
    require(permit(), "Isolated pilot capacity required")
    import numpy as np
    import torch
    from hpo import design, fit
    from hpo.preflight import job
    from tier1_improvement.earth_extensions import equal
    require(Path(fit.__file__).resolve() == (workspace / "rl-hpo/extras/hpo/fit.py").resolve(),
            "Wrong generic HPO implementation")
    require(__debug__, "Native assertions disabled")
    reg = data(workspace / r.BASE / "registration.json")
    details = {}
    for family, methods in design.METHODS.items():
        for method in methods:
            require(permit(), "Capacity withdrawn")
            spec = job(family, method, design.SEEDS[0], reg["parents"], obs_norm=method == "T6")
            step = spec["cfg"]["lanes"] * spec["cfg"]["steps"]
            train = fit.Worker.train
            trace = []

            def capture(model):
                require(permit(), "Capacity withdrawn")
                if model.num_timesteps == 2 * step:
                    trace.append((model.rollout_buffer.observations.copy(),
                                  model.rollout_buffer.actions.copy()))
                return train(model)

            with TemporaryDirectory() as folder, patch.object(fit.Worker, "train", capture):
                tmp = Path(folder)
                split, whole, pause = tmp / "split", tmp / "whole", tmp / "pause"
                for path in (split, whole):
                    atomic(path / "job.json", spec)
                # Pause at the first actual optimizer boundary. This creates a
                # rolling checkpoint rather than a milestone/export shortcut.
                pause.touch()
                fit.fit(split, 2 * step, 1e20, pause)
                pause.unlink()
                entry = r._run(split, spec, {2 * step}, {p: sha(p) for p in split.glob("*.pt")})
                require(entry["age"] == step and entry["file"].startswith("state-rolling-"),
                        "No checkpoint-safe interruption")
                with patch.object(fit, "latest", lambda p: r.strict_latest(p, entry)):
                    fit.fit(split, 2 * step, 1e20, pause)
                fit.fit(whole, 2 * step, 1e20, pause)
                require(len(trace) == 2, "Missing continuation samples")
                for x, y in zip(*trace, strict=True):
                    np.testing.assert_array_equal(x, y)
                outputs = [torch.load(p / f"state-{2*step}.pt", map_location="cpu",
                                      weights_only=False) for p in (split, whole)]
                a, b = outputs
                for key in ("job_sha", "policy", "optimizer", "torch", "random", "age", "updates"):
                    require(equal(a[key], b[key]), f"{family} {method} {key}")
                for key in ("starts", "obs"):
                    np.testing.assert_array_equal(a[key], b[key])
                for key in ("physics", "numpy"):
                    for x, y in zip(a[key], b[key], strict=True):
                        np.testing.assert_array_equal(x, y)
                require((a["stats"] is None) == (b["stats"] is None), "Normalization mismatch")
                if a["stats"] is not None:
                    for field in ("mean", "var", "count"):
                        np.testing.assert_array_equal(getattr(a["stats"], field), getattr(b["stats"], field))
                details[f"{family}/{method}"] = dict(job_sha=digest(spec), restored=entry["age"],
                                                    final=a["age"], updates=a["updates"])
    require(set(design.METHODS) == {"switch", "wide", "running", "hurdle"} and len(details) == 6,
            "Generic family coverage")
    return dict(gate="recovery", passed=True, skips=0, compatibility=digest(compatibility),
                checks=len(details), actual_ppo=True, age_regressions=0, families=4,
                exact=True, implementation=sha(Path(fit.__file__)), details=details)
