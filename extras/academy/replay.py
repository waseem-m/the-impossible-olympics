"""Build a self-contained classroom comparison from frozen development checkpoints."""
import argparse
import base64
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from academy.environment import HOME,OUT,EXAMS,STILL
from academy.exam import trial
from academy.train import sha
from academy.timetable import ARMS, plan

NAMES = dict(zip(ARMS,("Direct","Progressive","Academy","Mixed","Refreshers","No vertical","Running first")))
WEEKS = [0,4,12,28,36,52,64,96,128]


def pack(q):
    # Store actual samples every 20 ms, plus the exact stop. No interpolation.
    # Translation in 0.5 mm increments, delta coded. Angles to 1/8000 rad.
    idx = list(range(0,len(q)-1,10))+[len(q)-1]
    v = q[idx].copy()
    v[:,0] = np.diff(np.rint(v[:,0]*2000),prepend=0.)
    v[:,1:] = np.rint(v[:,1:]*8000)
    assert np.max(abs(v))<32768
    buf = v.astype("<i2")
    test = buf.astype(float)
    test[:,0] = np.cumsum(test[:,0])/2000.
    test[:,1:] /= 8000.
    assert np.max(abs(test-q[idx]))<=.000251
    return base64.b64encode(buf.tobytes()).decode()


def diagnosis(result,q):
    """Separate a missed stationary command from the loss of upright control."""
    if result["skill"] not in STILL or result["status"]!="miss":
        return ""
    last = q[-201:]
    assert len(last)==201
    if np.max(abs(last[:,0]))>=.6:
        return "Left zone"
    if np.max(abs(last[20:,0]-last[:-20,0]))/.04>=.8:
        return "Still moving"
    if np.max(abs(last[:,2]))>=.45:
        return "Tilting"
    assert result["skill"]=="up" and result["rest"] and not result["jumps"]
    return "Jump missed"


def prepare(args):
    tag,path,task,key = args
    result,bars,e = trial(path,task,key)
    q = e.trace[:result["stop"]+1]
    details = [{k:b[k] for k in ("x","height","hit","jump","check","cross","passed")} for b in bars]
    return tag,dict(**result,why=diagnosis(result,q),bars=details,push=e.push_t*4,force=round(e.force,3),
                    src=sha(path),trace=hashlib.sha256(q.tobytes()).hexdigest(),pose=pack(q))


def art():
    import cv2 as cv
    from track import layers
    sky,flags,ground = layers(0)
    def jpg(arr):
        ok,encoded = cv.imencode(".jpg",arr,[cv.IMWRITE_JPEG_QUALITY,93])
        assert ok
        return "data:image/jpeg;base64,"+base64.b64encode(encoded).decode()
    return dict(sky=jpg(np.vstack([cv.resize(sky[92:], (1980,340)),flags[:,:1980]])),track=jpg(ground))


def player_template(name):
    html = (HOME/name).read_text()
    assert html.count("ACADEMY_PAINTER\n")==1
    return html.replace("ACADEMY_PAINTER\n",(HOME/"painter.js").read_text())


def render(target,data):
    html = player_template("classroom.html.in")
    assert html.count("ACADEMY_DATA")==1
    compact = json.dumps(data,separators=(",",":"),allow_nan=False)
    target.write_text(html.replace("ACADEMY_DATA",compact))
    print("Exported",len(data["tapes"]),"tapes,",target.stat().st_size,"bytes")


def build(group,seed,slots,key,dest,workers):
    jobs = []
    for arm in ARMS:
        folder = OUT/group/f"{arm}-{seed}"
        setup = json.loads((folder/"setup.json").read_text())
        assert (folder/"complete.json").exists()
        assert slots%128==0 and setup["order"]==[t for t in plan(arm,seed) for _ in range(slots//128)]
        for week in WEEKS:
            slot = week*slots//128
            path = folder/f"{slot}.pt"
            assert path.is_file(),path
            for task in EXAMS:
                jobs.append((f"{arm}/{week}/{task}",path,task,key))
    with get_context("fork").Pool(workers) as p:
        records = dict(p.imap(prepare,jobs,chunksize=7))
    assert len(records)==len(jobs)
    data = dict(seed=seed,start=key,names=NAMES,weeks=WEEKS,slots=slots,pilot=group.startswith("rate"),
                tapes=records,orders={a:plan(a,seed) for a in ARMS},**art())
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"data.json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False))
    render(dest/"Academy.html",data)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group")
    p.add_argument("seed",type=int)
    p.add_argument("slots",type=int)
    p.add_argument("key",type=int)
    p.add_argument("folder")
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--refresh",action="store_true")
    a = p.parse_args()
    dest = OUT/a.folder
    if a.refresh:
        render(dest/"Academy.html",json.loads((dest/"data.json").read_text()))
    else:
        build(a.group,a.seed,a.slots,a.key,dest,a.workers)
