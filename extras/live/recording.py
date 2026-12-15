"""Two optional offline recordings of the 20-second app, separate from the study."""
import argparse
import json
from pathlib import Path
import subprocess as sp
import tempfile

import cv2 as cv
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from art27 import font
from hud import draw
from meet import CUP, check_replay
from protocol import ROOT, digest
from show import Show
from track import label, text, AQUA, LIME, DARK, white, gold, preload

cv.setNumThreads(1)
DISPLAY = ROOT / "generated/display/20-81001"
FILMS = ROOT / "generated/showreel"
SCRIPTS = {"cup": CUP, "legs": ("Legs", "Partner", "Biped")}
BEFORE, COUNT, RACE, AFTER = 100, 150, 1000, 150
LENGTH = BEFORE + COUNT + RACE + AFTER
TIPS = {
    "Qualifier": (
        "The 20-second Cup",
        "Each athlete trained for this duration. Who will cover the most ground on Earth?",
        "Blitz trained on Earth. Atlas practised in fixed worlds. Jolt experienced switches.",
        "The three simulations share a clock. No runner can push another.",
        "Every heat awards 3, 2 and 1 points. A tie splits the points for those places."),
    "Moon Bounce": (
        "The gravity test",
        "Watch the gap between each runner and its ground shadow.",
        "The gravity change affects the flight and the next landing.",
        "A runner can keep moving forward after a tumble. Every metre counts.",
        "Each runner meets the same scheduled changes, regardless of position."),
    "Butter Track": (
        "The ice test",
        "Look for the sliding foot that keeps moving after it lands.",
        "A foot can touch the ground and still fail to push back effectively.",
        "Distance at the horn includes any metres gained while sliding.",
        "A sudden loss of grip can change the stride without deciding the race."),
    "Sleepy Leg": (
        "The motor test",
        "The three back motors will weaken together. The front motors keep full drive.",
        "Listen for the change. Compare the live speeds on the left.",
        "Power returns on schedule. The body keeps its position and velocity.",
        "The Cup rewards total distance, including the metres after power returns."),
    "Medley": (
        "The Medley",
        "Four five-second legs. Earth, Moon, ice and Earth. The score carries over.",
        "A single policy controls each runner through all four legs.",
        "The clock keeps running through the final switch.",
        "Gold goes to the highest total over all five races."),
    "Legs": (
        "One policy, twice",
        "Each purple leg sees its own joints, the torso and the clock.",
        "The close-ups show how the same network responds to the two legs.",
        "The controller can stay upright by moving both legs together.",
        "Surviving the race leaves open the question of alternating feet."),
    "Partner": (
        "One policy fixed",
        "Cyan and purple keep a trained right-leg controller. Only the left learned further.",
        "The right controller keeps acting. Its parameters stayed fixed during training.",
        "The two starting noise levels affected training. Both runners now use mean actions.",
        "Orange uses the shared policy. The other two had additional training."),
    "Biped": (
        "Six motors together",
        "The new purple policy controls both legs. A fall stops that lane.",
        "Count a new lead only when one foot carries weight and leads by at least 10 cm.",
        "The gait goal also requires four lead changes in the final five seconds.",
        "This is one Live start. The selected walker finished 95 of 100 new test starts.")
}


def evidence(mode):
    return json.loads((DISPLAY/mode.replace(" ", "_")/"race.json").read_text())


def caption(im, name, frame):
    # In the recording only, repurpose two navigation strips for the caption.
    im[4:84, 1601:] = DARK
    label(im, "LIVE EXHIBITION", 1751, 45, 23, gold, .5)
    im[986:] = DARK
    title, *notes = TIPS[name]
    part=0 if frame < 500 else 1 if frame < 875 else 2 if frame < 1250 else 3
    line=notes[part]
    assert font(33,"BlackItalic").getlength(title)<390
    assert font(30,"Heavy").getlength(line)<1440
    text(im,title,36,1030,33,LIME)
    im[1005:1056,439:442]=AQUA
    label(im,line,473,1030,30,white,face="Heavy")
    return im


def sound(signals, total):
    # Synthesised crowd, countdown and event cues. No microphone or narration.
    hz=48000
    ticks=hz//50
    n=total*ticks
    rng=np.random.default_rng(81001)
    buf=np.zeros((n,2),np.float32)
    crowd=butter(3,[230,2900],btype="bandpass",fs=hz,output="sos")
    for i in (0,1):
        x=sosfilt(crowd,rng.normal(size=n))
        buf[:,i]=x*(.017/x.std())
    def tone(f, a, b, length, gain, pan=0):
        t0=ticks*f
        t=np.arange(min(n-t0,int(length*hz)))/hz
        env=np.exp(-4*t/length)*np.minimum(1,210*t)*np.minimum(1,(length-t)*80)
        wave=gain*env*np.sin(2*np.pi*(a*t+(b-a)*t*t/(2*length)))
        buf[t0:t0+len(t)]+=wave[:,None]*np.array([1-pan,1+pan])
    for f,key in signals:
        if key=="tick":
            tone(f,659,659,.27,.16)
        elif key=="go":
            tone(f,1318,1318,.58,.15)
            tone(f,130,48,.48,.22)
        elif key in ("end","intro"):
            for j,note in enumerate([392,494,587,784] if key=="end" else [392,587,784]):
                tone(f+6*j,note,note,.86,.125)
                tone(f+6*j,note/2,note/2,.7,.095)
        else:
            lo,hi=[(490,750),(520,1060),(981,325),(166,63)][key]
            tone(f,lo,hi,.92,.145)
            tone(f,199,45,.78,.23)
        if key in ("end","go",0,1,2,3):
            a=f*ticks
            t=np.arange(min(n-a,hz*2))/hz
            buf[a:a+len(t)]*=(1+np.sin(t*np.pi/2)*np.exp(-.66*t))[:,None]
    buf[:9600]*=np.linspace(0,1,9600)[:,None]
    buf[-24000:]*=np.linspace(1,0,24000)[:,None]
    return (np.tanh(buf*1.25)*32000).astype(np.int16)


def run(name,preview=False):
    modes=SCRIPTS[name]
    frames=LENGTH*len(modes)
    FILMS.mkdir(exist_ok=True)
    target=FILMS/("live-"+name+".mp4")
    proof=DISPLAY/("live-"+name+".json")
    if not preview and (target.exists() or proof.exists()):
        raise FileExistsError("Choose a new working tree to render again.")
    preload()
    show=Show(modes[0],81001,logs=None,seconds=20)
    signals=[]
    meta=[";FFMETADATA1"]
    stats=[]
    with tempfile.TemporaryDirectory(dir=FILMS) as temp:
        base=Path(temp)
        encoded=base/"stream.mp4"
        if not preview:
            cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pixel_format","bgr24","-video_size",
                 "1920x1080","-framerate","50","-i","-","-an","-c:v","libx264","-preset","veryfast",
                 "-pix_fmt","yuv420p","-threads","3","-crf","18",str(encoded)]
            encoder=sp.Popen(cmd,stdin=sp.PIPE)
        try:
            for j,mode in enumerate(modes):
                start=j*LENGTH
                show.load(mode)
                expected=evidence(mode)
                assert not expected["inputs"] and show.heat.plan.key==expected["plan"]["key"]
                print("Recording",mode,"at",start/50,flush=True)
                meta.extend(["[CHAPTER]","TIMEBASE=1/50",f"START={start}",f"END={start+LENGTH}","title="+mode])
                signals.extend([(start,"intro"),(start+100,"tick"),(start+150,"tick"),
                                (start+200,"tick"),(start+250,"go"),(start+1250,"end")])
                last=0
                for f in range(LENGTH):
                    if f==BEFORE:
                        show.start()
                    if f>=BEFORE+COUNT and f<BEFORE+COUNT+RACE:
                        assert show.phase=="live"
                        assert abs(show.heat.seconds-(f-250)/50)<=show.heat.dt*.501
                        if last!=show.heat.world:
                            last=show.heat.world
                            signals.append((start+f,last))
                    if f in (0,1250) or 100<=f<1250:
                        if not preview or f in (0,190,442,690,1010,1250):
                            im=caption(draw(show),mode,f)
                            if preview:
                                out=ROOT/"generated/qa/broadcast"
                                out.mkdir(parents=True,exist_ok=True)
                                assert cv.imwrite(str(out/(name+f"-{j}-{f}.jpg")),im)
                    if not preview:
                        encoder.stdin.write(im.data)
                    if BEFORE<=f<BEFORE+COUNT+RACE:
                        show.advance(1/50)
                assert show.phase=="end"
                check_replay(expected,show.latest)
                assert json.loads(json.dumps(show.latest))==expected
                stats.append(dict(mode=mode,key=show.heat.plan.key,frame=start,
                    state_action_sha256=expected["state_action_sha256"],metres=expected["metres"],
                    totals=show.total.tolist() if name=="cup" else None))
        finally:
            show.close()
            if not preview:
                encoder.stdin.close()
                assert encoder.wait()==0
        if preview:
            return
        wavfile.write(base/"audio.wav",48000,sound(sorted(signals),frames))
        (base/"meta").write_text("\n".join(meta)+"\n")
        file=base/"final.mp4"
        sp.run(["ffmpeg","-loglevel","error","-n","-i",str(encoded),"-i",str(base/"audio.wav"),
                "-f","ffmetadata","-i",str(base/"meta"),"-map","0:v","-map","1:a","-map_chapters","2",
                "-c:v","copy","-c:a","aac","-b:a","160k","-movflags","+faststart",str(file)],check=True)
        check=json.loads(sp.check_output(["ffprobe","-v","error","-of","json","-show_chapters","-show_streams",str(file)]))
        v,a=check["streams"][:2]
        assert len(check["chapters"])==len(modes) and v["avg_frame_rate"]=="50/1"
        assert int(v["nb_frames"])==frames and (v["width"],v["height"])==(1920,1080)
        assert int(a["sample_rate"])==48000 and abs(float(a["duration"])-frames/50)<.003
        sp.run(["ffmpeg","-v","error","-xerror","-threads","2","-i",str(file),"-f","null","-"],check=True)
        file.rename(target)
        proof.write_text(json.dumps(dict(frames=frames,seconds=frames/50,sha256=digest(target),
                                          chapters=stats,cues=sorted(signals)),indent=2)+"\n")
        print("Finished",target,frames,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=SCRIPTS)
    p.add_argument("--preview",action="store_true")
    args=p.parse_args()
    run(args.name,args.preview)

