"""Benchmark one frozen pilot. Include both transfers in CPU-simulator round trips."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from academy.environment import OUT
from academy.train import sha

KEYS = ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net")


@torch.inference_mode()
def benchmark(file,steps=120):
    torch.set_num_threads(1)
    state = torch.load(file,weights_only=True,map_location="cpu")
    rows = []
    rng = np.random.default_rng(22612)
    gpu = torch.cuda.is_available()
    for n in (1,16,256,2048):
        x = torch.tensor(rng.uniform(-1.,1.,(n,64)),dtype=torch.float32)
        for mode in (["cpu","cuda"] if gpu else ["cpu"]):
            weights = [(state[k+".weight"].to(mode),state[k+".bias"].to(mode)) for k in KEYS]
            def simulate():
                a = x.to(mode)
                for i,(w,b) in enumerate(weights):
                    a = torch.nn.functional.linear(a,w,b)
                    if i!=2:
                        a = a.tanh()
                return a.clamp(-1.,1.).cpu()
            for _ in range(24):
                result = simulate()
            if mode=="cpu":
                reference = result.clone()
            diff = float(torch.max(abs(reference-result)))
            samples = []
            for _ in range(7):
                start = perf_counter()
                for _ in range(steps):
                    simulate()
                samples.append((perf_counter()-start)*1e6/steps)
            rows.append(dict(batch=n,device=mode,median_us=round(float(np.median(samples)),3),
                             runs_us=[round(v,3) for v in samples],max_diff=diff))
    return dict(policy=sha(file),torch=torch.__version__,cuda=torch.version.cuda,threads=1,
        device=torch.cuda.get_device_name(0) if gpu else None,steps=steps,rows=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args = p.parse_args()
    stats = benchmark(OUT/"rate22/academy-3201/128.pt")
    for r in stats["rows"]:
        print(r["batch"],r["device"],r["median_us"],r["max_diff"])
    with args.out.open("x") as f:
        json.dump(stats,f,indent=2)
