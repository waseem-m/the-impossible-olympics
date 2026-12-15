"""Check individual matched training contrasts without treating starts as seeds."""
import argparse
import json
from pathlib import Path
import torch
from ledger import designs
from measure import export
from practice import OUT,sha,save


def pairs():
    for i in range(5):
        m=lambda arm:f"swim2/{arm}{i}" if i or arm=="driftFree" else "swim1/"+arm
        yield m("velocity"),m("root"),["root"]
        yield m("lane"),m("driftFree"),["drift"]
        yield f"swim3/velocity{i}",f"swim3/root{i}",["root"]
        for kind in ("velocity","root"):
            yield f"swim3/{kind}{i}",m(kind),["gamma"]
    for i in range(3):
        read=f"matchedcat/read{i}" if i else "adaptive1/jump"
        yield read,f"matchedcat/range{i}",["range_only"]
        yield read,f"matchedcat/blank{i}",["blind"]
        yield f"catfinal/read{i}",f"catfinal/range{i}",["range_only"]
        yield f"catfinal/read{i}",f"catfinal/ordinary{i}",["economy"]
    yield "adaptive1/jump","matchedcat/flat0",["flat"]
    yield "physics3/all","physics3/flat",["course"]
    yield "physics7/all","physics7/home",["course"]
    yield "physics8/open","physics8/fixed",["only_worlds"]
    yield "physics9/pace","physics9/control",["pace"]
    for k in ("leg","moon","ice","mix"):
        yield "physics4/"+k,"quiet/"+k,["disabled_warning"]
    yield "timing/margin","timing/fixed",["range_only"]
    yield "runup/first","runup/fixed",["range_only"]
    yield "finish/seven","finish/usual",["finish_bonus"]
    yield "adapt/low","adapt/control",["range_only"]
    yield "adapt/low","adapt/without",["economy","excess_cost","precision_weight"]
    yield "budget/slope","budget/gratis",["energy"]
    yield "pace/load","pace/normal",["pace"]
    yield "reserve/reserve","reserve/uncosted",["proximity"]
    yield "arc/raise","arc/plain",["range_only"]
    yield "flight/focus","flight/constant",["range_only"]
    yield "stride/adjust","stride/fixed",["range_only"]
    yield "stride/rapid","stride/still",["pace"]
    for tag in ("fast","gauge","steady"):
        yield "clock/"+tag,"clock/"+tag+"Full",["clock_floor"]
    for k in range(3):
        yield f"length/slow{k}",f"length/usual{k}",["lr"]
        yield f"spacing/read{k}",f"spacing/zero{k}",["spacing"]
    for tag in ("wide","fast"):
        yield "horizon/"+tag,"horizon/"+tag+"Short",["lam"]
    yield "preview/align","preview/plain",["entry_reward"]
    yield "preview/track","preview/free",["entry_reward"]
    for tag in ("off","near","long"):
        yield "cadence/"+tag+"Cost","cadence/"+tag,["entry_risk"]
    for extra in ("","Cost"):
        for tag in ("near","long"):
            yield "cadence/"+tag+extra,"cadence/off"+extra,["preview_extent"]
    yield "touch/frozen","touch/blocks",["fraction"]
    yield "endure/read","endure/range",["range_only"]
    yield "endure/two","endure/one",["hold"]
    yield "flying/gauge","flying/constant",["range_only"]
    for event in ("moon","ice","leg","mix"):
        yield "balance/"+event,"balance/"+event+"Free",["spin_cost"]
        yield "noise/"+event+"Wide","noise/"+event+"Low",["std"]
        yield "timed/"+event+"Move","timed/"+event+"Exact",["move_by"]
    for kind in ("cat","walk"):
        for j in (0,1):
            yield f"order/{kind}rise{j}",f"order/{kind}shuffle{j}",["bar_order"]
    for k in (0,1):
        yield "noise/barWide"+str(k),"noise/barLow"+str(k),["std"]
        yield "allowance/room"+str(k),"allowance/tight"+str(k),["margin"]


def check(out,plan_only=False):
    cfg=dict(designs())
    results=[]
    for a,b,changes in pairs():
        x,y=cfg[a],cfg[b]
        different=sorted(k for k in set(x)|set(y) if x.get(k)!=y.get(k))
        assert different==sorted(changes),(a,b,different)
        row=dict(a=a,b=b,task=x["task"],seed=x["seed"],changes="+".join(changes),
                 a_value=str([x.get(k) for k in changes]),b_value=str([y.get(k,.99 if k=="gamma" else None) for k in changes]),
                 steps_each=x["rounds"]*x.get("size",2048))
        if not plan_only:
            pa,pb=OUT/a,OUT/b
            aa,bb=[json.loads((path/"config.json").read_text()) for path in (pa,pb)]
            assert aa["cfg"]==x and bb["cfg"]==y
            ae=aa["args"]==bb["args"]
            option_differences=sorted(k for k in set(aa["args"])|set(bb["args"]) if aa["args"].get(k)!=bb["args"].get(k))
            if changes==["spacing"]:
                assert ae and x["spacing"] and not y["spacing"]
                samples=[json.loads((p/"first.json").read_text()) for p in (pa,pb)]
                # Before the first update the only possible difference is
                # the new sensor value. If none of the eight lanes passes
                # bar one, even these observations can be identical.
                assert set(samples[0])==set(samples[1])
                assert {k for k,v in samples[0].items() if v!=samples[1][k]}<={"observations"}
            elif changes==["lr"]:
                assert option_differences==["learning_rate"]
                assert aa["args"]["learning_rate"]==x["lr"] and bb["args"]["learning_rate"]==y["lr"]
                assert "floor" not in x and "floor" not in y
                assert json.loads((pa/"first.json").read_text())==json.loads((pb/"first.json").read_text())
            elif changes==["gamma"]:
                assert option_differences==["gamma"]
                assert aa["args"]["gamma"]==x["gamma"]==1 and bb["args"]["gamma"]==y.get("gamma",.99)==.99
                sampled=[json.loads((p/"first.json").read_text()) for p in (pa,pb)]
                assert set(sampled[0])==set(sampled[1])
                assert {k for k,v in sampled[0].items() if v!=sampled[1][k]}=={"advantages","returns"}
            elif changes==["lam"]:
                assert option_differences==["gae_lambda"]
                assert aa["args"]["gae_lambda"]==x["lam"] and bb["args"]["gae_lambda"]==y["lam"]
            else:
                assert ae
            assert aa["parent"]==bb["parent"]
            assert aa["steps"]==bb["steps"]==row["steps_each"]
            for here in (pa,pb):
                assert json.loads((here/"done.json").read_text())["steps"]==row["steps_each"]
            ta,tb=[torch.load(path/"0.pt",map_location="cpu",weights_only=True) for path in (pa,pb)]
            assert ta.keys()==tb.keys()
            changed={k for k in ta if not torch.equal(ta[k],tb[k])}
            expected={"log_std"} if changes==["std"] else set()
            assert changed==expected,(a,b,changed)
            if changes==["spacing"]:
                for kind in ("policy","value"):
                    col=ta[f"mlp_extractor.{kind}_net.0.weight"][:,-162:]
                    assert torch.count_nonzero(col)==0
            if changed:
                assert x["std"]>y["std"]>0.
                for model,c in ((ta,x),(tb,y)):
                    assert torch.allclose(model["log_std"].exp(),torch.full_like(model["log_std"],c["std"]))
            row.update(identical_initial_tensors=len(ta)-len(changed),
                       changed_tensors="+".join(sorted(changed)),parent=aa["parent"] or "random",args_equal=int(ae),
                       differing_ppo_options="+".join(option_differences))
        results.append(row)
    print("Training pairs",len(results),"configurations matched",flush=True)
    if not plan_only:
        out.mkdir(parents=True,exist_ok=False)
        export(out/"pairs.csv",results)
        save(out/"verified.json",dict(contrasts=len(results),pairs=sha(out/"pairs.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT/"checks"/"matched")
    p.add_argument("--plan",action="store_true")
    opt=p.parse_args()
    check(opt.out,opt.plan)

