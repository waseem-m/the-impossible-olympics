"""Audit the compact classroom export without regenerating a film."""
import json
from pathlib import Path
import subprocess
from hashlib import sha256
from arena_runtime.classroom import NAME
from arena_runtime.comparison import remove_crowd
from arena_runtime.race import rerun
from arena_runtime.registry import HERE, Registry
from arena_runtime.timeline import Timeline


def verify(folder, registry, full=False):
    src = Path(folder)
    card = json.loads((src/(NAME+".json")).read_text())
    expected = card["sha256"]
    if not full:
        copy = json.loads((src/(NAME+"-copy.json")).read_text())
        assert copy["master_sha256"] == expected and copy["frames"] == card["frames"]
        expected = copy["copy_sha256"]
    video = src/(NAME+".mp4")
    assert sha256(video.read_bytes()).hexdigest() == expected
    probe = json.loads(subprocess.check_output(["ffprobe","-v","error","-of","json","-show_entries",
        "stream=codec_name,nb_frames,r_frame_rate,width,height,duration",video]))
    v,a = probe["streams"]
    assert v["codec_name"]=="h264" and a["codec_name"]=="aac" and v["r_frame_rate"]=="50/1"
    assert (v["width"],v["height"])==((1920,1080) if full else (1280,720))
    assert int(v["nb_frames"])==card["frames"]==round(float(v["duration"])*50)
    doc = card["data"]["receipt"]
    actual = rerun(doc,registry)
    tape = Timeline.replay(doc,registry)
    control = remove_crowd(tape)
    assert control.summary()==card["data"]["comparison"]
    assert actual.receipt()==doc and actual.ticket.key==45017600
    assert control.cues==(5000,10000)
    assert control.prefix_samples==(501,501,2501)
    print("Verified",v["nb_frames"],"frames and",control.prefix_samples,"matched poses to first change")
    for label,sim in (("Crowd",actual),("Schedule",control.scheduled.race)):
        line = sim.receipt()["lanes"][1]
        print(label,line["name"],line["mm"],"mm",sum(b["jump"] for b in line["bars"]),"legal jumps")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master",type=Path)
    args=p.parse_args()
    verify(args.master or HERE/"films",Registry(),bool(args.master))
