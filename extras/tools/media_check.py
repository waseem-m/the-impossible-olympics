"""Compare each classroom film with its roster, trajectories and encoded pictures."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
from multiprocessing import get_context
import subprocess
import numpy as np
import cv2 as cv
from geometry import audit
from measure import export,spec,trial
from practice import ROOT,OUT,save,sha
from extra_meet import Ticket,CARDS,replay,plain,entrant
from field_film import verify_race,POOL
from probe import take,CONDITIONS
from impact import compare as contact

FILMS=ROOT/"films"


def clips():
    text=(ROOT/"player/programme.js").read_text().strip()
    names=[z["name"] for z in json.loads(text.removeprefix("window.PROGRAMME=").removesuffix(";"))]
    # Concatenated reels are verified frame for frame by assemble.py. Here
    # we independently validate every individual movie feeding the reels.
    return ["overture" if n=="Classroom_90" else n for n in names]


def media(clip,document):
    file=FILMS/(clip+".mp4")
    assert document["name"]==clip and document["sha256"]==sha(file)
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(file)]))
    v,s=info["streams"]
    assert v["codec_name"]=="h264" and v["pix_fmt"]=="yuv420p"
    assert (v["width"],v["height"])==(1920,1080)
    assert Fraction(v["avg_frame_rate"])==Fraction(v["r_frame_rate"])==document["fps"]==50
    assert int(v["nb_frames"])==document["frames"]
    assert s["codec_name"]=="aac" and int(s["sample_rate"])==48000
    assert abs(float(v["duration"])-float(s["duration"]))<=.04
    samples=sorted((FILMS/"stills").glob(clip+"-*.jpg"))
    assert samples
    ids=[int(p.stem.rsplit("-",1)[-1]) for p in samples]
    assert ids[-1]<document["frames"]
    expr="select="+"+".join("eq(n\\,"+str(k)+")" for k in ids)
    run=["ffmpeg","-nostdin","-v","error","-xerror","-threads","1","-filter_threads","1","-i",str(file),
         "-vf",expr,"-fps_mode","passthrough","-an","-pix_fmt","bgr24","-threads","1","-f","rawvideo","-"]
    diffs=[]
    with subprocess.Popen(run,stdout=subprocess.PIPE) as proc:
        for p in samples:
            q=np.frombuffer(proc.stdout.read(1080*1920*3),dtype=np.uint8).reshape(1080,1920,3)
            jpg=cv.imread(str(p))
            diffs.append(float(cv.absdiff(jpg,q).mean()))
        assert not proc.stdout.read(1)
        assert proc.wait()==0
    assert max(diffs)<6.,(clip,ids,diffs)
    return dict(clip=clip,seconds=v["duration"],frames=document["frames"],width=1920,height=1080,
                rate=50,audio=s["codec_name"],checks=len(ids),max_mean_channel_error=max(diffs),
                sha256=sha(file),record=sha(file.with_suffix(".json")))


def geometry(name,task,q,records):
    rows=audit(name,task,np.asarray(q),records)
    assert all(not r["overlap"] for r in rows if r["verified"])
    return rows


def frame_order(frames):
    for case in (0,1):
        seq=[tick for k,tick,_ in frames if k==case]
        assert seq[0]==-115 and 0 in seq and max(seq)>300
        assert all(0<=b-a<=2 for a,b in zip(seq,seq[1:]))
    return True


def validate(item):
    name,preview=item
    d=json.loads((FILMS/(name+".json")).read_text())
    cv.setNumThreads(1)
    meta=media(name,d)
    raw=d["data"]
    evidence=[]
    scores=[]
    count=0
    if name.startswith("race-"):
        match=Ticket(**raw["ticket"])
        assert match.key==81001 and name=="race-"+match.event and match.seconds==20
        roster=None
        if preview and match.event=="pool":
            roster=[entrant(n,t,"pool",s) for n,t,s in POOL]
        race,record=verify_race(match,roster)
        assert record==raw
        second=replay(raw,roster)
        for i,lane in enumerate(race.lanes):
            np.testing.assert_array_equal(lane.q,second.lanes[i].q)
            if match.bars:
                evidence.extend(geometry(name+" "+lane.name,match.task,lane.q,lane.detail))
            scores.append(dict(clip=name,**lane.info))
            count+=1
        race.close()
        second.close()
    elif name=="pool-lens":
        from pool_lens import verify as recheck
        count=recheck(raw)
        assert d["frames"]==len(raw["frames"])
    elif name=="reversal":
        from reversal import verify_movie
        evidence.extend(verify_movie(raw))
        assert d["frames"]==len(raw["frames"])
        count=len(raw["lanes"])
    elif name=="overture":
        from overture import COUNT
        assert d["frames"]==COUNT==len(raw["ticks"]) and raw["dt"]==.01
        assert raw["task"]=="cat" and raw["key"]==81001 and raw["branch"]=="high"
        file,cfg=spec("cat",raw["source"])
        assert sha(file)==raw["weights"]
        c=next(z for z in CONDITIONS if z[0]==raw["branch"])
        row,u,t,q=take(file,cfg,raw["key"],c,complete=True)
        assert row["digest"]==raw["digest"] and row["jump"]==1
        crossing=row["cross"]
        assert raw["ticks"]==list(range(crossing-41,crossing))+[crossing]*(COUNT-41)
        assert json.loads((FILMS/"height-gauge-81001.json").read_text())["data"]["source"]==raw["source"]
        count=1
    elif name=="collision-test":
        for x in raw:
            task=x["body"]
            f,cfg=spec(task,"Jolt" if task=="cat" else "Walker")
            r=contact(task,x["key"],f,cfg)
            assert plain(r)==x and x["max_pre_dx"]==0.
            count+=2
    elif name=="timing":
        from clocking import scene_list,FLAT,REAL,KEY
        from geometry import axes,distance
        f,cfg=spec(raw["task"],raw["source"])
        records=raw["records"]
        assert raw["hash"]==sha(f) and raw["key"]==KEY and raw["selected"]
        assert len({r["pre"] for r in records.values()})==1
        assert raw["ticks"]==scene_list(records) and len(raw["ticks"])==d["frames"]
        assert all(l==r for phase,l,r in raw["ticks"] if phase not in ("approach","rise","cross","top"))
        cut=next(i for i,r in enumerate(raw["ticks"]) if r[0]=="box")
        for seq in (raw["ticks"][:cut],raw["ticks"][cut:]):
            for n in (1,2):
                assert all(0<=b[n]-a[n]<=3 for a,b in zip(seq,seq[1:]))
        conditions={x[0]:x for x in CONDITIONS}
        q_by_name={}
        for branch in FLAT+REAL:
            r=records[branch]
            row,u,t,q=take(f,cfg,KEY,conditions[branch],complete=True)
            assert all(("" if v is None else str(v))==r[k] for k,v in row.items())
            q_by_name[branch]=q
            if branch in REAL:
                trial_record,detail=trial(f,cfg,KEY,"walk","varied",override=dict(first=.40,cue=row["reading_cm"]/100))
                evidence.extend(geometry(name+" "+branch,"walk",q,detail[:1]))
            count+=1
        t=int(records["under"]["impact"])
        stop=raw["ticks"][-1][1]+1
        np.testing.assert_array_equal(q_by_name["under"][:t],q_by_name["mark12"][:t])
        np.testing.assert_array_equal(q_by_name["high"][:stop],q_by_name["mark40"][:stop])
        p,radii,links,dt=axes("walk",q_by_name["high"][:stop])
        sep=distance(p,radii,float(records["high"]["bar"]),.4)
        i,k=np.unravel_index(sep.argmin(),sep.shape)
        assert int(i)==raw["closest"]["tick"] and links[k]==raw["closest"]["part"]
        assert raw["closest"]["metres"]==float(sep.min())>0.
    elif name=="half-metre":
        from runup_film import Shift
        video=Shift()
        assert video.proof==raw and len(video.shots)==d["frames"]
        f,cfg=spec("walk",raw["source"])
        for item,lane in zip(raw["heats"],video.lanes):
            result,detail=trial(f,cfg,raw["key"],"walk","varied",override=dict(first_x=item["m"],first=.4))
            assert detail[0]["hit"]==item["hit"]
            assert detail[0]["jump"]==item["verified"]
            assert int(detail[0]["cross"])==item["cross"]
            evidence.extend(geometry(name+" "+str(item["m"]),"walk",lane["q"],detail[:1]))
            count+=1
    elif name=="one-centimetre":
        from centimetre import Film, DT
        replayed=Film()
        assert replayed.proof==raw and len(replayed.frames)==d["frames"]
        a,b,c=raw["traces"]
        assert [r["sample"]["reading_cm"] for r in (a,b,c)]==[12,12,42]
        assert [r["sample"]["height_cm"] for r in (a,b,c)]==[41,42,42]
        assert [r["sample"]["jump"] for r in (a,b,c)]==[1,0,1]
        assert [r["sample"]["impact"] for r in (a,b,c)]==[-1,2344,-1]
        assert abs(a["nearest_mm"]-6.66)<.01 and a["closest_tick"]==2347
        for phase in (0,1):
            part=[frame for frame in replayed.frames if frame[0]==phase]
            assert all(0<=y[1]-x[1]<=2 for x,y in zip(part,part[1:]))
            assert part[-1][1]>max((c if phase else a)["sample"]["landed"],0)+.2/DT
        count=3
    elif name=="photo-review":
        from photo import tapes,schedule
        from geometry import axes,distance
        lanes=tapes()
        frames,_,_=schedule(lanes)
        assert raw["recordings"]==[[l["data"] for l in line] for line in lanes]
        assert plain(frames)==raw["ticks"] and len(frames)==d["frames"] and raw["key"]==81001
        assert frame_order(frames)
        for line in lanes:
            for lane in line:
                r=lane["data"]
                f,cfg=spec("walk",r["source"])
                assert r["weights"]==sha(f)
                cond=next(c for c in CONDITIONS if c[0]==r["branch"])
                result,u,t,q=take(f,cfg,81001,cond,complete=True)
                assert r["digest"]==result["digest"] and r["jump"]==result["jump"]
                np.testing.assert_array_equal(u,lane["u"])
                np.testing.assert_array_equal(q,lane["q"])
                p,rad,names,dt=axes("walk",q)
                gap=distance(p,rad,result["bar"],.40)
                a,k=np.unravel_index(gap.argmin(),gap.shape)
                assert names[k]==r["nearest"] and a==r["near_tick"]
                assert float(r["nearest_mm"])==gap.min()*1000
                assert round(float(result["crossing_gap"])*100,3)==round(r["gap_at_cross_cm"],3)
                row,bars=trial(f,cfg,81001,"walk","varied",override=dict(first=.4,cue=cond[2]/100))
                evidence.extend(geometry(name+" "+r["branch"]+" "+r["source"],"walk",q,bars[:1]))
                count+=1
    elif name=="training-room":
        from practice_film import Movie,DATA
        from tools.development import rows
        video=Movie(DATA)
        assert video.proof==raw and len(video.shots)==d["frames"]
        for r in rows(DATA/"branches.csv"):
            if r["key"]!="81001" or r["branch"] not in ("low","high"):
                continue
            task,src=r["task"],r["source"]
            f,cfg=spec(task,src)
            branch=next(c for c in CONDITIONS if c[0]==r["branch"])
            row,u,t,q=take(f,cfg,81001,branch,complete=True)
            assert row["digest"]==r["digest"] and row["pre"]==r["pre"]
            result,detail=trial(f,cfg,81001,task,"varied",override=dict(first=branch[1]/100,cue=branch[2]/100))
            assert detail[0]["jump"]==row["jump"]
            evidence.extend(geometry(name+" "+src+" "+r["branch"],task,q,detail[:1]))
            count+=1
        assert count==42
    elif name.startswith("verdict-"):
        from verdict import check,FRAMES
        still=raw["still"]
        data=check(raw["task"])
        assert data=={k:v for k,v in raw.items() if k!="still"}
        assert not raw["preview"] and raw["total"]==100 and d["frames"]==FRAMES
        f,cfg=spec(raw["task"],raw["source"])
        cond=next(z for z in CONDITIONS if z[0]==still["branch"])
        assert still["key"]==81001 and cond[0]=="high"
        row,u,t,q=take(f,cfg,still["key"],cond,complete=True)
        assert row["cross"]==still["tick"] and row["digest"]==still["digest"] and row["jump"]==1
        count+=1
    elif raw.get("marker"):
        from io import BytesIO
        from marker import schedule
        f,cfg=spec(raw["task"],raw["source"])
        assert raw["hash"]==sha(f) and raw["key"]==81001
        assert [r["branch"] for r in raw["branches"]]==["mark12","mark40"]
        conditions={x[0]:x for x in CONDITIONS}
        assert len({r["pre"] for r in raw["branches"]})==1
        ticks,marks=schedule(raw["dt"],raw["start"],raw["branches"])
        assert ticks==raw["ticks"] and d["frames"]==len(ticks) and marks==raw["bounds"]
        assert all(a<=b for a,b in zip(ticks[:-1],ticks[1:]))
        for r in raw["branches"]:
            tape=BytesIO()
            row,u,t,q=take(f,cfg,raw["key"],conditions[r["branch"]],archive=tape,complete=True)
            assert row["collision"]==0 and row["jump"] is None
            assert all(("" if v is None else str(v))==r[k] for k,v in row.items())
            tape.seek(0)
            with np.load(tape) as recording:
                assert float(recording["dt"])==raw["dt"] and int(recording["appearance"])==raw["start"]
                assert len(q)>max(ticks)
                assert float(recording["gap"][row["peak_at"]])==row["peak_gap"]
                np.testing.assert_array_equal(q[:raw["start"]+1],recording["q"][:raw["start"]+1])
            count+=1
    elif "branches" in raw:
        f,cfg=spec(raw["task"],raw["source"])
        conditions={x[0]:x for x in CONDITIONS}
        for r in raw["branches"]:
            row,u,t,q=take(f,cfg,raw["key"],conditions[r["branch"]],complete=True)
            for col in ("digest","pre","observed","peak_gap","hit","jump","clean","decision","impact","flight"):
                assert str(row[col])==r[col],(name,col,row.get(col),r[col])
            b=dict(bar=1,x=row["bar"],height=row["height_cm"]/100,jump=row["jump"],
                   clean=row["clean"],hit=row["impact"],stable=row["stable"],off=row["off"],
                   passed=row["passed"],land=row["landed"])
            # The marker-window peak and the entire flight maximum can
            # differ. Obtain the latter from independent crossing analysis.
            ticket=Ticket(raw["task"],key=int(raw["key"]),height="varied")
            result,detail=trial(f,cfg,ticket.key,ticket.task,"varied",
                     override=dict(first=b["height"],cue=row["reading_cm"]/100))
            assert all(detail[0][k]==v for k,v in b.items())
            evidence.extend(geometry(name+" "+r["branch"],raw["task"],q,detail[:1]))
            count+=1
    else:
        ticket=Ticket(**raw["ticket"])
        starter=raw["source"]
        pilot=isinstance(starter,dict)
        source=starter["root"] if pilot else starter
        f,cfg=spec(ticket.task,source)
        from io import BytesIO
        tape=BytesIO()
        result,bars=trial(f,cfg,ticket.key,ticket.event,ticket.height,override=ticket.options(1),record=tape)
        if pilot:
            assert plain(bars[0])==starter["bar"] and result["digest"]==starter["metrics"]["digest"]
        else:
            assert result["digest"]==raw["result"]["digest"] and plain(bars)==raw["bars"]
            if name=="seven":
                from seven import SOURCE,summary
                assert ticket.key==90102 and source==SOURCE and ticket.height=="high"
                assert raw["selected"] and raw["comparison"]==summary()
                assert raw["hash"]==sha(f) and raw["result"]["all_jumps"]==1
                assert raw["ticks"]==[[10*i,1] for i in range(1001)]
                assert raw["before_card"]==raw["first_frame"]+1001
            if name.startswith("steps-"):
                from course_card import STAIRS
                from stairs import frame_schedule
                assert ticket.key==81001 and ticket.layout==STAIRS and ticket.lab==0
                assert f and sha(f)==raw["hash"]
                assert raw["before_card"]-raw["first_frame"]==len(raw["ticks"])
                assert [x["height"] for x in bars]==[h/100 for h in STAIRS]
                tape.seek(0)
                with np.load(tape) as record:
                    assert plain(frame_schedule(len(record["qpos"]),float(record["dt"]),bars))==raw["ticks"]
        tape.seek(0)
        with np.load(tape) as archive:
            evidence=geometry(name,ticket.task,archive["qpos"],bars)
        count+=1
    meta.update(verified_lanes=count,certified=sum(r["verified"] for r in evidence))
    print(name,meta["checks"],"frames matched",count,"runs matched",flush=True)
    return meta,evidence,scores


def run(out,workers,preview):
    names=clips()
    assert len(set(names))==len(names)
    if not preview:
        from compare import verify
        verify()
        assert {name[5:] for name in names if name.startswith("race-")}==set(CARDS)
        from tools.assemble import SEQUENCES
        assert {clip for seq in SEQUENCES.values() for clip,_ in seq}<=set(names)
    out.mkdir(parents=True,exist_ok=False)
    with get_context("fork").Pool(workers) as pool:
        meta,evidence,scores=zip(*pool.map(validate,[(name,preview) for name in names],chunksize=1))
    export(out/"films.csv",meta)
    export(out/"gaps.csv",[r for rr in evidence for r in rr])
    export(out/"races.csv",[r for rr in scores for r in rr])
    save(out/"checked.json",dict(preview=preview,clips=len(meta),frames=sum(r["frames"] for r in meta),
         checked_pictures=sum(r["checks"] for r in meta),verified_lanes=sum(r["verified_lanes"] for r in meta),
         files={p.name:sha(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT/"checks"/"media")
    p.add_argument("--preview",action="store_true")
    p.add_argument("-j",type=int,default=2)
    a=p.parse_args()
    run(a.out,a.j,a.preview)

