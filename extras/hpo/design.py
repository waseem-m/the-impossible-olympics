"""Registered treatment space and paired allocations for deadline PPO."""
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from zoneinfo import ZoneInfo

from scipy.stats import qmc

TZ = ZoneInfo("Asia/Jerusalem")
PACKAGE = datetime(2026, 12, 27, 12, tzinfo=TZ).timestamp()
CUTOFF = datetime(2026, 12, 31, 8, 30, tzinfo=TZ).timestamp()
GIB = 1 << 30
def storage_floors():
    configured = os.getenv("OLYMPICS_RESERVE_GIB")
    if configured is None:
        return 45 * GIB, 50 * GIB
    reserve = int(configured) * GIB
    if reserve < 0:
        raise ValueError("Storage reserve cannot be negative")
    return reserve, reserve


FLOORS = storage_floors()
PANEL = dict(dev=list(range(98611000, 98611024)), validation=list(range(98612000, 98612048)),
             independent=list(range(98613000, 98613096)), stress=list(range(98614000, 98614048)))
SEEDS = (206101, 206102, 206103)
REPEAT = (206201, 206202, 206203, 206204, 206205, 206206)
METHODS = dict(switch=("uniform",), wide=("whole",), running=("T5", "T6"), hurdle=("direct", "ramp"))
HORIZONS = dict(switch=(900_000, 1_800_000, 3_600_000, 7_200_000),
                wide=(1_572_864, 3_145_728, 6_291_456),
                running=(3_000_000, 6_000_000, 9_000_000, 18_000_000),
                hurdle=(3_145_728, 6_291_456, 12_582_912, 25_165_824))
RANGES = dict(fresh_lr_multiplier=[.25, 4.], warm_lr_multiplier=[.25, 2.],
              schedule=["native", "constant"], gamma=[.99, .993, .995, .998, .999],
              lam=[.90, .95, .965, .98, .995], normalize=[False, True],
              clip=[.10, .15, .20, .30], entropy=[0., .0001, .001],
              batch_multiplier=[.5, 1., 2.], epochs=[4, 7, 10, 15],
              rollout_multiplier=[.5, 1., 2.], noise=[.5, 1., 1.5],
              vf=[.25, .5, 1.], grad=[.25, .5, 1.], actor=[64, 128],
              activation=["tanh", "relu"])
FROZEN = ("Switch", "Flux", "horizon/wide/1536", "Spring")

BASE = dict(
    running=dict(gamma=.99, lam=.95, lanes=6, steps=500, batch=150, epochs=10, lr=1e-4, std=math.exp(-.5), actor=64, critic=64),
    hurdle=dict(gamma=.993, lam=.965, lanes=16, steps=128, batch=256, epochs=7, lr=.00022, std=.5, actor=64, critic=64),
    switch=dict(gamma=.99, lam=.95, lanes=6, steps=500, batch=150, epochs=10, lr=3e-5, std=.08, actor=32, critic=32),
    wide=dict(gamma=.998, lam=.995, lanes=8, steps=512, batch=512, epochs=7, lr=9e-6, std=None, actor=128, critic=128),
)


def recipe(family, **overrides):
    defaults = dict(BASE[family], normalize=False, clip=.18 if family=="wide" else .20, entropy=0.,
                    vf=.5, grad=.5, activation="tanh", lr_mult=1., schedule="native", obs_norm=False, noise=1.)
    return dict(defaults, **overrides)


def rate(family, cfg, age):
    value = cfg["lr"]
    if cfg["schedule"] == "native":
        if family == "running":
            value = 1e-4 - 9e-5 * min(1., max(0., (age-3_000_000)/6_000_000))
        if family == "hurdle":
            value = .00004 + .00018 * min(1., max(0., 2*(1-age/12_582_912)))
    return value * cfg["lr_mult"]


def block(name, family, recipes, end, *, seeds=SEEDS, extension=0, exploration=False, basis=None, focus=None):
    return dict(id=name, family=family, recipes=recipes, methods=METHODS[family], seeds=list(seeds),
                end=end, extension=extension, exploration=exploration, basis=basis, focus=focus)


def initial_blocks():
    b = recipe
    sw = {"base": b("switch"), "low": b("switch", lr_mult=.3),
          "norm": b("switch", normalize=True), "low-norm": b("switch", lr_mult=.3, normalize=True)}
    wi = {"base": b("wide"), "low": b("wide", lr_mult=.3),
          "trace": b("wide", lam=.98), "low-trace": b("wide", lr_mult=.3, lam=.98)}
    ru = {"base": b("running"), "long-credit": b("running", gamma=.998, lam=.98)}
    hu = {"base": b("hurdle"), "low": b("hurdle", lr_mult=.3)}
    return [
        block("switch-warm", "switch", sw, 1_800_000),
        block("wide-warm", "wide", wi, 3_145_728),
        block("running-cross", "running", ru, 9_000_000),
        block("hurdle-cross", "hurdle", hu, 12_582_912),
        block("running-factorial", "running", dict(ru, gamma=b("running", gamma=.998),
              trace=b("running", lam=.98)), 9_000_000, exploration=True),
        block("hurdle-factorial", "hurdle", dict(hu, norm=b("hurdle", normalize=True),
              **{"low-norm":b("hurdle", lr_mult=.3, normalize=True)}), 12_582_912, exploration=True),
        block("running-normalization", "running", dict(base=b("running"), obs=b("running", obs_norm=True)),
              9_000_000, exploration=True),
        block("hurdle-critic-width", "hurdle", dict(base=b("hurdle"), critic=b("hurdle", critic=128)),
              12_582_912, exploration=True),
    ]


def sobol(family, count, *, skip=0):
    """Generate a stable prefix independent of the requested chunk size."""
    engine = qmc.Sobol(d=9, scramble=True, seed=71319 + list(BASE).index(family))
    default = recipe(family)
    seen = {digest(default)}
    # Skip combinations already in the targeted design.
    for item in initial_blocks():
        if item["family"] == family:
            seen.update(digest(r) for r in item["recipes"].values())

    def pick(axis, u):
        options = RANGES[axis]
        return options[min(int(u*len(options)), len(options)-1)]

    accepted = 0
    while accepted < skip+count:
        for point in engine.random(16):
            lo, hi = RANGES["warm_lr_multiplier" if family in ("wide","switch") else "fresh_lr_multiplier"]
            mult = round(lo * (hi/lo)**point[0], 4)
            batch = int(default["batch"] * pick("batch_multiplier", point[7]))
            cfg = recipe(family, lr_mult=mult, schedule=pick("schedule",point[1]),
                         gamma=pick("gamma",point[2]), lam=pick("lam",point[3]),
                         normalize=pick("normalize",point[4]), clip=pick("clip",point[5]),
                         entropy=pick("entropy",point[6]), batch=batch, epochs=pick("epochs",point[8]))
            token = digest(cfg)
            if token in seen or cfg["steps"]*cfg["lanes"] % batch:
                continue
            seen.add(token)
            accepted += 1
            if accepted > skip:
                yield cfg
            if accepted == skip+count:
                return


def mechanism_blocks():
    """Low-priority controlled probes, eligible only after a matching diagnostic."""
    for family in METHODS:
        base = recipe(family)
        end = initial_sobol_end(family)
        def cell(**changes):
            return dict(base, **changes)
        variants = {
            "reuse": (dict(base=base, fewer=cell(epochs=max(4,base["epochs"]//2))), "ratio"),
            "batch-epochs": (dict(base=base, wide=cell(batch=2*base["batch"]),
                 fewer=cell(epochs=max(4,base["epochs"]//2)),
                 both=cell(batch=2*base["batch"],epochs=max(4,base["epochs"]//2))), "ratio"),
            "rate-clip": (dict(base=base, low=cell(lr_mult=.3), narrow=cell(clip=.1),
                 both=cell(lr_mult=.3,clip=.1)), "ratio"),
            "exploration": (dict(base=base, quiet=cell(noise=.5), entropy=cell(entropy=.001),
                 both=cell(noise=.5,entropy=.001)), "saturation"),
            "value": (dict(base=base, low=cell(vf=.25), high=cell(vf=1.)), "critic"),
            "grad": (dict(base=base, low=cell(grad=.25), high=cell(grad=1.)), "grad"),
            "rollout": (dict(base=base, short=cell(steps=base["steps"]//2),
                 long=cell(steps=base["steps"]*2)), "critic"),
        }
        if family in ("running","hurdle"):
            variants.update(actor=(dict(base=base, wide=cell(actor=128)), "critic"),
                            activation=(dict(base=base, relu=cell(activation="relu")), "critic"))
        for label,(recipes,signal) in variants.items():
            yield block(f"{family}-{label}",family,recipes,end,exploration=True,focus=signal)


def initial_sobol_end(family):
    return dict(running=6_000_000,hurdle=6_291_456,switch=1_800_000,wide=3_145_728)[family]


def sobol_block(family, offset, candidates):
    recipes = {"base":recipe(family)}
    recipes.update({f"s{offset+i:04}":cfg for i,cfg in enumerate(candidates)})
    return block(f"{family}-sobol-{offset:04}",family,recipes,initial_sobol_end(family),
                 seeds=SEEDS[:2],exploration=True,focus="sobol")


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def run_id(family, method, cfg, seed):
    return f"{family}-{method}-{seed}-{digest(cfg)[:14]}"


def lanes(block):
    return [(method, label, cfg, seed, run_id(block["family"],method,cfg,seed))
            for seed in block["seeds"] for label,cfg in block["recipes"].items() for method in block["methods"]]


def milestones(family, end):
    return sorted({n for n in HORIZONS[family] if n<=end} | {end})
