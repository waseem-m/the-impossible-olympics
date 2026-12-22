"""A common side-on course for recorded 24 m biped exams. No generated joint poses."""
from argparse import ArgumentParser
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from academy import cinema as c
from academy.environment import layout
from academy.projection import poses
from academy.train import sha
from art27 import AA,ink,navy,white,colors,gold,mix,slash
from lens_extra import chip,marque,draw_bar,typefit as text,MINT,COLD,RED
from track import layers,tile

SHADOW = ink("14345a")
FAINT = ink("6790bc")
ICE = ink("dfedff")
DARK = ink("061127")
CHECKER = "a0ee184042984a622da398f2c772e6e0e2e87cbd1a8b6f4890202952ac2012a9"
cv.setNumThreads(1)


def title(im,name,tag,back="THE IMPOSSIBLE OLYMPICS"):
    marque(im,name,back,808)
    chip(im,tag,838,31,645,COLD,navy,25)


def curve(v):
    r = min(1.,max(0.,v))
    return r*r*(3-2*r)


def tint(im,x,y,w,h,col=navy,alpha=.8):
    box = im[y:y+h,x:x+w]
    cv.addWeighted(box,1.-alpha,np.broadcast_to(np.array(col,np.uint8),box.shape),alpha,0.,box)


def badge(im,x,y,width,words,tone):
    slash(im,x,y,width,52,tone,17)
    text(im,words,x+width/2,y+26,25,navy,.5,"BlackItalic",width-40)


def stat(im,count,total,col,frame,x,y,width=795,unit=""):
    extent = round(width*(count/total)*curve(frame/53))
    slash(im,x,y,width,31,SHADOW,10)
    if extent>10:
        slash(im,x,y,extent,31,col,10)
    text(im,f"{count} / {total}"+unit,x+width+266,y+15,37,white,1.,"BlackItalic",240)


def dark(night=False):
    return c.fade(surface(72.,390.,3,night))


def surface(scale,origin,n,night):
    """Track, wall and skyline have different scroll rates."""
    im = np.empty((1080,1920,3),np.uint8)
    im[:]=navy
    sky,rail,rubber = layers(3 if night else 0)
    z = (411.-origin)/scale
    tile(im[:272],sky[68:],47+z*.48)
    tile(im[272:328],rail,z*9.8)
    r = 106./scale
    mat = np.array([[r,0,(-origin*r)%rubber.shape[1]],[0,rubber.shape[0]/600.,0]],np.float32)
    cv.warpAffine(rubber,mat,(1920,600),dst=im[328:928],flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,
                  borderMode=cv.BORDER_WRAP)
    for y in np.linspace(329,926,n+1,dtype=int):
        cv.line(im,(0,y),(1919,y),ICE,4,AA)
    return im


@dataclass
class Run:
    title: str
    data: dict
    q: np.ndarray
    color: tuple

    def __post_init__(self):
        self.stop = int(self.data["stop"])
        self.ok = bool(int(self.data["success"]))
        self.hit = int(self.data["hit"])
        self.x = self.q[:,0]
        self.body = poses(self.q)
        assert self.q.shape==(self.stop+1,9) and self.stop<=6000 and np.isfinite(self.q).all()
        assert self.ok==(self.data["status"]=="pass")

    def reading(self,t):
        if t>=self.stop:
            if self.ok:
                return f"{self.stop*.002:.3f} s",MINT
            flag = {"fall":"FELL","timeout":"TIME","invalid":"NO JUMP","contact":"TOUCH"}
            return flag[self.data["status"]],RED
        if self.hit!=-1 and self.hit<=t:
            return "TOUCH",RED
        return f"{self.x[t]:.2f} m",white


class Track:
    """One clock. The shortest scale covers both ends of every athlete including falls."""
    def __init__(self,runs,night=False):
        self.runs = runs
        self.n = len(runs)
        assert self.n in (2,3)
        self.night = night
        self.bases = (588,887) if self.n==2 else (499,697,897)
        self.max_scale = 108. if self.n==2 else 75.
        self.key = int(runs[0].data["key"])
        self.bars = layout(runs[0].data["skill"],self.key)
        self.last = max(item.stop for item in runs)
        for item in runs:
            np.testing.assert_array_equal(item.q[0],runs[0].q[0])
            assert layout(item.data["skill"],int(item.data["key"]))==self.bars
        # Symmetric time smoothing uses recorded horizontal position for framing only.
        x = np.array([np.pad(m.x,(0,self.last-m.stop),mode="edge") for m in runs])
        lo,hi = x.min(0),x.max(0)
        kernel = np.hanning(361)
        smooth = lambda v:np.convolve(np.pad(v,180,mode="edge"),kernel/kernel.sum(),"valid")
        mid = smooth(.5*(lo+hi))
        scale = np.minimum(self.max_scale,1360./np.maximum(1.,smooth(hi-lo)+1.))
        mid = np.maximum(mid,6.25)
        origin = 1110.-scale*mid
        self.s = np.minimum(scale,1370./np.maximum(1.,hi-lo))
        self.start = np.clip(origin,408.-self.s*lo,1778.-self.s*hi)
        assert (self.start+lo*self.s>=407.99).all() and (self.start+hi*self.s<=1778.01).all()

    def paint(self,t,notes=None,focus=None):
        tick = max(0,min(int(t),self.last))
        origin,scale = self.start[tick],self.s[tick]
        im = surface(scale,origin,self.n,self.night)
        for m in range(25):
            x = round(origin+m*scale)
            if not 0<=x<1920:
                continue
            if m==0:
                cv.line(im,(x,329),(x,925),white,5,AA)
            if m==24:
                for a in range(43):
                    for j in (0,1):
                        xx,y = x+j*14,328+a*14
                        cv.rectangle(im,(xx,y),(xx+14,y+14),white if (j+a)%2 else navy,-1)
            for y in self.bases:
                major = m%5==0
                cv.line(im,(x,y+12),(x-2,y+(28 if major else 21)),ICE,3 if major else 2,AA)
        for x,h in self.bars:
            u = round(origin+x*scale)
            if 84<=u<=1836:
                chip(im,f"{h*100:.0f} cm",u-73,268,146,white,navy,24)
        for meter,label in ((0,"START"),(24,"24 m")):
            x = round(origin+meter*scale)
            if 80<x<1840:
                chip(im,label,x-75,268,150,navy,gold,24)
        for i,(run,y) in enumerate(zip(self.runs,self.bases,strict=True)):
            k = min(tick,run.stop)
            x = run.x[k]
            for position,h in self.bars:
                u = origin+position*scale
                if -10<u<1930:
                    draw_bar(im,u,y,h,scale)
            c.render_body(im,(run.q,run.body),k,y,origin,scale,run.color)
            if focus is not None and tick<run.stop:
                focus(im,i,round(origin+x*scale),y,scale,k)
            top = y-(162 if self.n==3 else 192)
            height = 146 if self.n==3 else 163
            slash(im,-29,top,344,height,navy,25)
            slash(im,-27,top,342,6,run.color,3)
            text(im,run.title,25,top+34,34,run.color,0.,"BlackItalic",254)
            value,shade = run.reading(tick)
            text(im,value,25,top+80,40,shade,0.,"BlackItalic",249)
            if notes:
                words,accent = notes[i]
                text(im,words,25,top+height-23,21,accent,0.,"Black",240)
        return im

    def ruling(self):
        times = [r.stop for r in self.runs if r.ok]
        if not times:
            return "No legal finishes"
        fastest = min(times)
        names = [r.title for r in self.runs if r.ok and r.stop==fastest]
        word = "Shared win" if len(names)>1 else "Winner"
        return f"{word}    /    {' + '.join(names)}    /    {fastest*.002:.3f} s"


def deliver(factory,description):
    parser = ArgumentParser(description=description)
    parser.add_argument("target",type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preview",action="store_true")
    group.add_argument("--verify",action="store_true")
    group.add_argument("--copy",type=Path,metavar="MASTERS")
    parser.add_argument("--gpu",action="store_true")
    params = parser.parse_args()
    film = factory()
    dest = params.target
    if params.verify:
        c.verify_film(film,dest)
    elif params.gpu or params.copy:
        root = Path(os.environ.get("OLYMPICS_RIVAL_EXTRAS",Path(__file__).resolve().parents[1])).resolve()
        if not (root/"rival/production.py").exists():
            raise FileNotFoundError("Set OLYMPICS_RIVAL_EXTRAS for optional GPU or screening encodes.")
        assert sha(root/"rival/production.py")==CHECKER
        if str(root) not in sys.path:
            sys.path.append(str(root))
        from rival import production
        assert Path(production.__file__).resolve().parents[1]==root
        if params.copy:
            production.compressed(film,params.copy,dest,params.gpu)
        else:
            production.make(film,dest,params.gpu,params.preview)
    else:
        dest.mkdir(parents=True,exist_ok=True)
        target = dest/(film.name+(".jpg" if params.preview else ".mp4"))
        if target.exists() or target.with_suffix(".json").exists():
            raise FileExistsError(target)
        c.output(film,dest,params.preview)
        if not params.preview:
            c.verify_film(film,dest)
    print(film.name,film.total,film.total/c.FPS,"s")
