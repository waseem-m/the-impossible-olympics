"""20-second walker demonstration. The replay renders actual MuJoCo substeps."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import cv2 as cv
import mujoco as mj
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from actors import actor
from lineup import LeadCounter, walk_manifest, receive
from meet import create, capsules
from track import Track, biped, BASES, label, gold, AQUA, DARK, white, colors, slash, text, MUTED, AA
from pilots import reset_key
from protocol import ROOT, digest
from walk import FootSensor, trial, environment
from walker_trials import checkpoint

TITLES = ("UPRIGHT BONUS 3", "EARLY GAIT", "NEW GAIT")
KEY = 82011
FPS = 50
OUT = ROOT/"generated"/"stride"
DEST = ROOT/"stadium"/"video"/"stride.mp4"
# Hold, full-speed run, final state, 1.2 s at one fifth speed, result.
N = 75 + 1000 + 75 + 300 + 100


def capture(name, epoch, key):
    """Check exact state after every action against an independent two-substep replay."""
    file, cfg = checkpoint(name, epoch)
    env = environment(cfg)
    policy = actor(file)
    m = env.model
    obs, _ = env.reset(seed=reset_key("walker2d", key))
    repeat = mj.MjData(m)
    view = mj.MjData(m)
    mj.mj_resetData(m, repeat)
    repeat.qpos[:] = env.data.qpos
    repeat.qvel[:] = env.data.qvel
    mj.mj_forward(m, repeat)
    monitor, sensor = LeadCounter(), FootSensor(m)
    poses, q, force, commands, changes = [], [], [], [], [0]
    ids = np.arange(1, m.ngeom)
    assert m.opt.timestep == .002 and env.dt == .008 and env.limit == 2500
    def save():
        q.append(repeat.qpos.copy())
        view.qpos[:] = repeat.qpos
        mj.mj_fwdPosition(m, view)
        poses.append(capsules(m, view, ids, [0, 2], [env.x0, 0]))
    save()
    force.append(sensor.read(repeat)[:3])
    while True:
        u = policy(obs)
        commands.append(u.copy())
        obs, _, end, trunc, _ = env.step(u)
        repeat.ctrl[:] = u
        for _ in range(2):
            mj.mj_step(m, repeat, nstep=2)
            save()
            force.append(sensor.read(repeat)[:3])
        np.testing.assert_array_equal(env.data.qpos, repeat.qpos)
        np.testing.assert_array_equal(env.data.qvel, repeat.qvel)
        monitor.update(*force[-1])
        changes.extend([changes[-1], monitor.changes])
        if end or trunc:
            break
    results = trial(policy, cfg, key, detail=True)
    assert monitor.changes == results["changes"] and env.x == results["metres"]
    assert env.fallen == (not results["finish"])
    footprint = np.array(poses)
    np.testing.assert_allclose(footprint[:,3,:,0].mean(1)-footprint[:,6,:,0].mean(1),np.array(force)[:,0],atol=1.e-12)
    result = dict(name=name, epoch=epoch, weights=digest(file), **results)
    state = dict(q=np.array(q), positions=footprint, forces=np.array(force),
                 u=np.array(commands), changes=np.array(changes))
    result["trace"] = hashlib.sha256(b"".join(a.tobytes() for a in state.values())).hexdigest()
    env.close()
    return result, state


class Lane:
    def __init__(self, info, state):
        self.info = info
        self.frames = state
        self.stop = len(state["q"])-1
        self.e = SimpleNamespace(t=self.stop//2)
        self.tick(0)

    def tick(self, t):
        self.i = min(t, self.stop)
        self.x = self.frames["q"][self.i,0]-self.frames["q"][0,0]
        self.fallen = self.i == self.stop and not self.info["finish"]
        self.changes = self.frames["changes"][self.i]
        self.gap, self.right, self.left = self.frames["forces"][self.i]

    def pose(self):
        return self.frames["positions"][self.i]


def schedule(i):
    if i < 75:
        return 0, "AT THE LINE"
    if i < 1075:
        return (i-75)*5, "LIVE"
    if i < 1150:
        return 5000, "FINISH"
    if i < 1450:
        return (i-1150)+450, "1/5 SPEED"
    return 5000, "FINISH"


def dashboard(im, h, kind, key):
    im[:80] = DARK
    im[949:] = DARK
    text(im, "THE IMPOSSIBLE OLYMPICS    /    THE STRIDE TEST", 38, 41, 38)
    text(im, kind, 1180, 41, 34, gold, .5)
    label(im, f"{h.seconds:05.2f} s", 1493, 41, 33, white, 1)
    label(im, f"Development    /    {key}", 1878, 41, 25, MUTED, 1)
    for j,lane in enumerate(h.lanes):
        x=22+633*j
        c=colors[j]
        slash(im,x,93,608,286,DARK,24)
        # Fixed magnification and a common floor for the three close-ups.
        p=(lane.pose()-[lane.x,0])*[111,-111]+[x+151,350]
        assert p[:,:,0].min()>=x+6 and p[:,:,0].max()<x+289
        assert p[:,:,1].min()>=114 and p[:,:,1].max()<378
        cv.line(im,(x+32,352),(x+264,352),(119,102,79),2,AA)
        biped(im,p,c,111,True)
        text(im,TITLES[j],x+281,142,30,c)
        label(im,"Supported lead changes",x+281,192,23)
        text(im,str(lane.changes),x+281,242,59,white)
        label(im,"Left load",x+281,304,21,AQUA)
        label(im,"Right load",x+426,304,21,gold)
        for force,tint,shift in ((lane.left,AQUA,281),(lane.right,gold,426)):
            cv.rectangle(im,(x+shift,329),(x+shift+120,343),(80,57,33),-1)
            if force>0 and not lane.fallen:
                cv.rectangle(im,(x+shift,329),(x+shift+round(min(1,force/5)*120),343),tint,-1)
        y=BASES[j]-138
        slash(im,-60,y,388,135,DARK,28)
        text(im,TITLES[j],34,y+32,25,c)
        label(im,f"{lane.x:.2f} m",34,y+80,36)
        if lane.fallen:
            label(im,f"Fell at {lane.info['seconds']:.2f} s",34,y+116,20,gold)
        elif kind=="FINISH":
            label(im,"Finished",34,y+116,20,AQUA)
    if kind=="FINISH":
        header="At the horn"
        caption="Remaining upright, travelling far and alternating support are three different goals."
    elif kind=="1/5 SPEED":
        header="Two feet, two colours"
        caption="Watch the loaded foot change. The bars show ground force, capped at five times body weight."
    elif kind=="AT THE LINE":
        header="Who will still be alternating after 20 seconds?"
        caption="All three walkers start in the same pose. The close-ups follow their own hips."
    else:
        header="A change counts when the other foot takes the lead and bears the load."
        caption="The leading foot must be 10 cm ahead and carry at least 10% of body weight. The other carries less."
    text(im,header,43,992,34,gold)
    label(im,caption,43,1042,28,white)


def render(h, camera, i):
    tick, kind=schedule(i)
    for lane in h.lanes:
        lane.tick(tick)
    h.seconds=tick*.004
    im=np.empty((1080,1920,3),np.uint8)
    camera.draw(im,h,False)
    dashboard(im,h,kind,h.plan.key)
    return im


def mix(timeline, dest):
    rate=48000
    unit=rate//FPS
    rng=np.random.default_rng(82011)
    bed=sosfilt(butter(3,[150,2600],"bandpass",fs=rate,output="sos"),
                rng.normal(size=(N*unit,2)),axis=0)
    audio=.012*bed/bed.std()
    def chime(i,f,hz,v,tone=.17,pan=0):
        pos=i*unit
        samples=np.arange(min(int(rate*tone),N*unit-pos))/rate
        wave=np.sin(2*np.pi*(f*samples+((hz-f)/(tone*2))*samples**2))
        wave*=v*np.exp(-4*samples/tone)*np.minimum(1,380*samples)*np.minimum(1,380*(tone-samples))
        audio[pos:pos+len(samples)]+=wave[:,None]*[1-pan,1+pan]
    for i in (0,25,50):
        chime(i,620,640,.09)
    chime(75,940,1050,.14,.48)
    for i in range(76,1450):
        if i==1150:
            chime(i,730,270,.11,.61)
            continue
        if timeline[i][0]>timeline[i-1][0]:
            right=timeline[i][1]>0
            chime(i,140 if right else 176,82,.086,.115,.32 if right else -.32)
    for off in (1075,1450):
        for i,f in enumerate([392,494,587,784]):
            chime(off+5*i,f,f,.1,.58)
    wavfile.write(dest,rate,(audio.clip(-.93,.93)*32760).astype('int16'))


def movie(preview):
    key = 82001 if preview else KEY
    if preview:
        target=("scale/63022_1_1",1408)
    else:
        manifest=walk_manifest()
        target=(manifest["source"],manifest["round"])
    folder=OUT/("draft" if preview else "release")
    folder.mkdir(exist_ok=True,parents=True)
    selections=[("upright",512),("alternating",832),target]
    cases=[capture(name,epoch,key) for name,epoch in selections]
    lanes=[Lane(info,frames) for info,frames in cases]
    for i,(info,data) in enumerate(cases):
        if not preview:
            assert digest(receive(i,False))==info["weights"]
        np.testing.assert_array_equal(data["q"][0],cases[0][1]["q"][0])
        np.savez_compressed(folder/f"lane{i}.npz",**data)
        print(i,info["name"],info["epoch"],info["metres"],info["changes"],info["finish"],flush=True)
    payload=json.dumps([info for info,_ in cases],default=lambda n:n.item(),indent=2)
    (folder/"runners.json").write_text(payload)
    h=SimpleNamespace(plan=create("Biped",key,False,20),lanes=lanes,pilot=True,world=0,ghosts=[])
    data=cases[2][1]
    def soundinfo(i):
        j=min(lanes[2].stop,schedule(i)[0])
        return data["changes"][j],data["forces"][j,0]
    mix([soundinfo(i) for i in range(N)],folder/"beat.wav")
    sample={0,109,187,537,972,1083,1216,1342,1527}
    if preview:
        for i in sorted(sample):
            im=render(h,Track(),i)
            assert cv.imwrite(str(folder/f"test{i}.png"),im)
        return
    assert not DEST.exists(), "Choose a fresh file, never replace an encoded film"
    args=["ffmpeg","-v","error","-n","-f","rawvideo","-pixel_format","bgr24",
          "-video_size","1920x1080","-framerate","50","-i","-","-i",str(folder/"beat.wav"),
          "-c:v","libx264","-threads","4","-crf","17","-preset","veryfast","-pix_fmt","yuv420p",
          "-c:a","aac","-ar","48000","-b:a","192k","-movflags","+faststart",str(DEST)]
    camera=Track()
    with subprocess.Popen(args,stdin=subprocess.PIPE) as p:
        for i in range(N):
            if i in (1150,1450):
                camera=Track()
            im=render(h,camera,i)
            if i in sample:
                assert cv.imwrite(str(folder/f"test{i}.png"),im)
            p.stdin.write(im.data)
        p.stdin.close()
        assert p.wait()==0
    print("Video",DEST,N,"frames",digest(DEST))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true",help="Use an earlier development policy on development key 82001.")
    movie(p.parse_args().preview)
