"""A deliberately labelled early development example, selected for a verified jump."""
import json
import cv2 as cv
import numpy as np
import mujoco as mj
from practice import ROOT,OUT,environment,save
from measure import spec,trial
from lens_extra import snapshot,flight_image,colors

def render():
    args=spec("cat","high1/spring/448")
    key=90104
    record=OUT/"first-flight.npz"
    row,bars=trial(*args,key,"cat",record=record)
    bar=bars[0]
    assert bar["jump"] and bar["height"]==.38
    save(OUT/"first-flight.json",dict(root="high1/spring/448",metrics=row,bar=bar,reason="First screen with a verified jump. Taller of the two successful first bars."))
    e=environment(args[1])
    e.reset(options={"key":key})
    data=np.load(record)
    dt=float(data["dt"])
    q=data["qpos"]
    poses=np.array([snapshot(e.model,e.view,e.ids,state,e.x0) for state in q])
    x=q[:,0]-e.x0
    image=flight_image("cat",poses,x,dt,bar,bar['cross'],"Blitz continuation",colors[0],
                       "PRACTICE    /    START 90104",lab=True)
    cv.imwrite(str(ROOT/"figures/first-jump.jpg"),image,[cv.IMWRITE_JPEG_QUALITY,95])

if __name__=="__main__":
    render()
