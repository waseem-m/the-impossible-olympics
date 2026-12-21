"""Alternating CPU gradient benchmark on real pilot states. No optimization."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from memory.train import BATCH, MINI, REMIND, STEPS, discrepancy, sha


def network(state, name):
    prefix = f"mlp_extractor.{name}_net"
    layers = [nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
              nn.Linear(64, 6 if name == "policy" else 1)]
    head = "action_net" if name == "policy" else "value_net"
    for i, key in zip((0, 2, 4), (prefix + ".0", prefix + ".2", head)):
        layers[i].load_state_dict({k: state[key + "." + k] for k in ("weight", "bias")})
    return nn.Sequential(*layers)


def measure(source, n=20):
    torch.manual_seed(49882)
    def read(file):
        return torch.load(source / file, map_location="cpu", weights_only=True)
    student = read("60.pt")
    actor = network(student, "policy")
    critic = network(student, "value")
    teacher = network(read("12.pt"), "policy").requires_grad_(False)
    logstd = nn.Parameter(student["log_std"])
    bank = read("states.pt")
    x = bank[:BATCH]
    memories = bank[torch.randint(len(bank), (REMIND * STEPS,))]
    # Fixed synthetic residuals, no simulator traffic or changes of weights.
    def gaussian(obs):
        return torch.distributions.Normal(actor(obs), logstd.exp())
    with torch.no_grad():
        old = gaussian(x)
        draws = old.sample()
        reference = old.log_prob(draws).sum(-1)
        advantage = torch.randn(len(x))
        returns = critic(x).flatten() + advantage
    params = [*actor.parameters(), *critic.parameters(), logstd]

    def sample(mode):
        started = perf_counter()
        if mode != "off":
            targets = teacher(memories)
        for i in range(STEPS):
            first = (i * MINI) % BATCH
            sl = slice(first, first + MINI)
            dist = gaussian(x[sl])
            ratio = (dist.log_prob(draws[sl]).sum(-1) - reference[sl]).exp()
            pg = -torch.min(advantage[sl]*ratio, advantage[sl]*ratio.clamp(.8, 1.2)).mean()
            vf = nn.functional.mse_loss(returns[sl], critic(x[sl]).flatten())
            loss = pg + .5 * vf
            if mode != "off":
                block = slice(i * REMIND, (i+1) * REMIND)
                loss = loss + (0. if mode == "zero" else .3) * discrepancy(actor(memories[block]), targets[block])
            for p in params:
                p.grad = None
            loss.backward()
            nn.utils.clip_grad_norm_(params, .5)
        return (perf_counter() - started) * 1000

    times = {"off": [], "zero": [], "coach": []}
    original = [p.detach().clone() for p in params]
    for m in times:
        sample(m)
    for i in range(n):
        for m in list(times)[::1 if i % 2 == 0 else -1]:
            times[m].append(round(sample(m), 3))
    assert all(torch.equal(p, q) for p, q in zip(params, original))
    return dict(threads=torch.get_num_threads(), batches=STEPS,
                bank=sha(source / "states.pt"), teacher=sha(source / "12.pt"), student=sha(source / "60.pt"),
                milliseconds=times, medians={m: float(np.median(v)) for m, v in times.items()})


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = measure(a.source)
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(result["medians"])
