"""A deterministic preview sheet and per-shot stills for visual checking."""
import os
from pathlib import Path
import sys

if "--smoke" in sys.argv:
    os.chdir("cache/smoke")
from movie import timeline,files
from art import cv,np

Path("stills").mkdir(exist_ok=True)
panels=[]
for i,key in enumerate(files):
    if key=="methods" and not Path("cache/methods.json").exists():
        continue
    shots=list(timeline(str(i) if i<6 else key))
    indices=[20,227,510,725,909,len(shots)-2]
    if key=="physics":
        indices=[50,252,534,691,891,len(shots)-2]
    elif key=="growth":
        indices=[35,350,700,1020,1410,len(shots)-2]
    elif key=="swap":
        indices=[20,265,580,963,1610,len(shots)-2]
    elif key=="moon":
        indices=[20,227,535,910,1092,len(shots)-2]
    for j in indices:
        h,t,start,end=shots[min(j,len(shots)-1)]
        img=h.frame(t,start,end)
        cv.imwrite(f"stills/{key}-{j}.jpg",img,[cv.IMWRITE_JPEG_QUALITY,93])
        panels.append(cv.resize(img,(480,270),interpolation=cv.INTER_AREA))
    print(key,len(shots),flush=True)
    del shots
cv.imwrite("stills/preview.jpg",np.vstack([np.hstack(panels[a:a+3]) for a in range(0,len(panels),3)]))
