"""Make two new audience heats per runner. No study or tuning starts are reused."""
from argparse import ArgumentParser
import base64
import json
import hashlib
import numpy as np
import mujoco as mj

from rival.game import Bank,assign,SEEDS
from rival.track import OUT,BASE,TIMES,HZ,RUNNERS,simulate,entrant,lane,sha
from rival.evaluate import ruler,trainer
from meet import capsules

DEMO = (374000,374001)


def encode(q,rig):
    ids,model,data = rig
    indices = list(range(0,len(q)-1,10))+[len(q)-1]
    raw = q[indices].copy()
    raw[:,0] -= q[0,0]
    raw[:,0] = np.diff(np.rint(raw[:,0]*4000),prepend=0.)
    raw[:,1:] = np.rint(raw[:,1:]*8000)
    assert np.max(abs(raw))<32768
    values = raw.astype("<i2")
    recon = values.astype(float)
    recon[:,0] = np.cumsum(recon[:,0])/4000.+q[0,0]
    recon[:,1:] /= 8000.
    worst = 0.
    for i,approx in zip(indices,recon):
        data.qpos[:] = q[i]
        mj.mj_fwdPosition(model,data)
        true = capsules(model,data,ids,[0,2],[q[0,0],0.])
        data.qpos[:] = approx
        mj.mj_fwdPosition(model,data)
        points = capsules(model,data,ids,[0,2],[q[0,0],0.])
        worst = max(worst,float(abs(true-points).max()))
    assert worst<.0006
    return base64.b64encode(values.tobytes()).decode(),round(worst*1e6,2)


def races(name,key):
    e,_ = lane(name)
    e.reset(options=dict(key=key,event="earth"))
    rig = (e.ids,e.model,mj.MjData(e.model))
    rows = []
    prev = None
    for j,t in enumerate(TIMES):
        result,sensors,_,proof,q = simulate(name,key,j,True)
        assert abs((q[-1,0]-q[0,0])-result[0])<1e-10
        if prev is not None:
            end = min(len(q),len(prev),4*TIMES[j-1]+1)
            assert np.array_equal(prev[:end],q[:end])
        prev = q
        body,err = encode(q,rig)
        rows.append(dict(t=t/HZ,r=result.tolist(),s=sensors.tolist(),digest=proof,
                         path=body,microns=err,qpos=hashlib.sha256(q.tobytes()).hexdigest()))
    return dict(walker=entrant(name)["name"],key=key,athlete=entrant(name)["sha256"],times=rows)


def record():
    dest = OUT/"audience"
    dest.mkdir(parents=True,exist_ok=True)
    for n in RUNNERS:
        for k in DEMO:
            p = dest/f"{n}-{k}.json"
            if p.exists():
                continue
            records = races(n,k)
            tmp = p.with_suffix(".partial")
            tmp.write_text(json.dumps(records,allow_nan=False,separators=(",",":")))
            tmp.replace(p)
            print(n,k,sha(p),flush=True)


def build(folder,tiny):
    import cv2 as cv
    from track import layers
    dest = OUT/"audience"
    heats = []
    selected = json.loads((OUT/folder/"selection.json").read_text())
    assert selected["tiny"]==tiny
    _,d = trainer(folder,"state",selected["mode"]["state"],SEEDS[0],tiny)
    model = ruler(d/"final.pt")
    for n in RUNNERS:
        for k in DEMO:
            r = json.loads((dest/f"{n}-{k}.json").read_text())
            assert r["athlete"]==entrant(n)["sha256"] and r["key"]==k
            scores,sensors,digests = [np.array([[a[field] for a in r["times"]]])
                for field in ("r","s","digest")]
            bank = Bank(np.array([k]),scores,sensors,digests)
            r["fixed"] = selected["best"][n]
            r["actor"] = int(assign(bank,"state",model)[0])
            r["rule"] = sha(d/"final.pt")
            heats.append(r)
    def image(arr):
        ok,z = cv.imencode(".jpg",arr,[cv.IMWRITE_JPEG_QUALITY,91])
        assert ok
        return "data:image/jpeg;base64,"+base64.b64encode(z).decode()
    art = []
    for scene in (0,3):
        sky,rail,floor = layers(scene)
        art.append([image(np.vstack([cv.resize(sky[92:],(1980,340)),rail[:,:1980]])),image(floor)])
    web = (BASE/"booth.html.in").read_text()
    assert web.count("GAME_DATA")==1
    payload = dict(demos=heats,pilot=tiny,art=art)
    dest = dest/("pilot" if tiny else "release")
    dest.mkdir(exist_ok=True)
    (dest/"data.json").write_text(json.dumps(payload,separators=(",",":")))
    page = dest/"Timing_Challenge.html"
    page.write_text(web.replace("GAME_DATA",json.dumps(payload,separators=(",",":"))))
    for r in heats:
        for row in r["times"]:
            del row["path"]
    (dest/"verification.json").write_text(json.dumps(dict(games=heats,film=sha(page)),indent=2)+"\n")
    print(page,page.stat().st_size,flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--capture",action="store_true")
    p.add_argument("--tiny",action="store_true")
    p.add_argument("--folder")
    a = p.parse_args()
    if a.capture:
        record()
    if a.folder:
        build(a.folder,a.tiny)
