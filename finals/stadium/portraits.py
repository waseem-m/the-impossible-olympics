"""Offline player backgrounds and controller portraits using the actual show starts."""
from pathlib import Path
import numpy as np
import cv2 as cv
from art import colors, background, runner, cat
from broadcast import traces

OUT=Path("../classroom/artwork")
OUT.mkdir(exist_ok=True,parents=True)


def still(key,t,s,anchor,name):
    data=dict(np.load(f"cache/{key}.npz"))
    pos=data["x"][:,t]
    k=int(data["tape"][t//5])
    cam=(pos.max()+pos.min())/2-(anchor-960)/s
    img=np.empty((1080,1920,3),np.uint8)
    bases=background(img,k,cam,s,t,3)
    for j,base in enumerate(bases):
        if k:
            traces(img,data,j,t,base,cam,s,k,colors[j])
        x,p=runner(img,data,j,t,base,cam,s,colors[j],k)
        assert p[:,:,0].min()>110 and p[:,:,0].max()<1810
    # The top edge of the original concept is reserved for lettering. Omit that strip.
    frame=img[108:1080,96:1824]
    assert frame.shape==(972,1728,3)
    cv.imwrite(str(OUT/(name+".jpg")),frame,[cv.IMWRITE_JPEG_QUALITY,97])


def portraits():
    data=dict(np.load("cache/0.npz"))
    for j,(name,t) in enumerate(zip(["blitz","atlas","jolt"],[421,421,421])):
        scale=315
        p=(data["pose"][j,t]-[data["x"][j,t],0])*[scale,-scale]+[600,600]
        obj,_=cat(None,p,colors[j],scale,False,t)
        x,y,w,h=cv.boundingRect(obj[:,:,3])
        cv.imwrite(str(OUT/(name+".png")),obj[y:y+h,x:x+w])


if __name__=="__main__":
    still(2,400,135,1375,"start")
    still(0,324,143,1320,"track")
    still(1,525,128,1250,"moon")
    still(3,620,139,1310,"motor")
    still(4,525,110,957,"trio")
    portraits()
