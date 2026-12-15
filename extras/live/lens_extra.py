"""The shared stadium, true capsule close-ups and photo-finish evidence."""
from functools import lru_cache
import math
import numpy as np
import cv2 as cv
import mujoco as mj

from art27 import (AA,W,H,white,black,gold,navy,colors,art,ink,point,slash,
                   poly,mix,blend,text,label as word)
from track import DARK,MUTED,AQUA,LIME,BLUE,robot,biped,swimmer,tile,layers
from meet import capsules

COLD=ink("a2cced")
RED=ink("ff695b")
MINT=ink("52f4c9")
LILAC=ink("baacff")
CHARCOAL=ink("061326")
NIGHT=ink("061b37")
SEA=ink("0077b0")
FORMS={"cat":"Cat","walk":"Biped","pool":"Swimmer","physics":"Biped"}


def typefit(im,words,x,y,size,c=white,align=0.,face="Black",width=None):
    if width:
        while word(words,size,c,face).shape[1]>width and size>12:
            size-=1
    text(im,words,x,y,size,c,align,face)


def marque(im,event,subtitle="THE IMPOSSIBLE OLYMPICS",length=855):
    slash(im,-75,-2,length+75,124,gold,68)
    slash(im,-75,-2,length+70,119,navy,66)
    for i,color in enumerate(colors):
        slash(im,31+34*i,27,54,65,color,32)
    typefit(im,subtitle,174,36,32,white,face="BlackItalic",width=length-247)
    typefit(im,event,173,82,39,gold,face="BlackItalic",width=length-258)


def chip(im,txt,x,y,w,accent=gold,bg=navy,size=24):
    slash(im,x,y,w,46,bg,15)
    typefit(im,txt,x+w/2,y+23,size,accent,.5,"BlackItalic",w-35)


def board(im,stat,label,x,accent=white):
    typefit(im,label,x,969,22,COLD,face="Black")
    typefit(im,stat,x,1021,47,accent,face="BlackItalic",width=401)


def draw_bar(im,x,base,h,s,status=None,detail=False):
    # Cross-section of the actual 11 cm box, with a narrow outline.
    c=RED if status=="hit" else MINT if status=="clear" else gold
    y=round(base-h*s)
    x1,x2=round(x-.055*s),round(x+.055*s)
    if x1==x2:
        x2+=1
    base=int(base)
    cv.rectangle(im,(x1-2,y-2),(x2+2,base+1),DARK,-1)
    cv.rectangle(im,(x1,y),(x2,base),c,-1)
    t=max(4,int(s*.035))
    for pt in range(base-t*2,y+t,-3*t):
        poly(im,[(x1,pt),(x1,pt+t),(x2,pt),(x2,pt-t)],mix(DARK,c,.12))
    cv.line(im,(x1-1,y),(x2+1,y),white,max(2,t//3),AA)
    cv.line(im,(x1-5,base+1),(x2+5,base+1),black,3,AA)
    if detail:
        x=round(x)
        xdim=x2+26
        cv.line(im,(xdim,base),(xdim,y),white,2,AA)
        for z in (base,y):
            cv.line(im,(xdim-6,z),(xdim+6,z),white,3,AA)
        chip(im,f"{round(h*100)} cm",x-67,base+25,135,white,navy,24)


def athlete(im,task,p,color,scale,base,root,t,weak=False,opacity=1.):
    if task=="cat":
        robot(im,p,color,scale,root,base,False,t,opacity<1)
    elif task=="pool":
        swimmer(im,p,color,scale,root)
    else:
        foot=point((root,base+1))
        cv.ellipse(im,foot,(max(4,int(.51*scale)),max(2,int(.028*scale))),0,0,360,DARK,-1,AA)
        biped(im,p,color,scale)
        if weak:
            for seg in p[4:7]:
                cv.line(im,*map(point,seg),gold,max(1,round(scale*.029)),AA)
            for pt in p[4:7,0]:
                cv.circle(im,point(pt),max(2,round(scale*.035)),gold,-1,AA)


@lru_cache(5)
def still(k):
    im=np.empty((H,W,3),np.uint8)
    sky,rail,tex=layers(k)
    im[:453]=cv.resize(sky,(W,453))
    im[453:519]=cv.resize(rail[:,:W],(W,66))
    im[519:923]=cv.resize(tex,(W,404))
    for y in (550,873):
        cv.line(im,(0,y),(W,y),white,4,AA)
    im[923:]=navy
    return im


def turf(k,anchor,s,base=813):
    im=still(k).copy()
    for j in range(-18,19):
        x=round(anchor+j*s)
        if -10<=x<W+10:
            cv.line(im,(x-13,618),(x+5,576),ink("ffc094"),5,AA)
            cv.line(im,(x-14,895),(x+12,895),white,3,AA)
    cv.line(im,(0,base+3),(W,base+3),ink("ffdfad"),2,AA)
    return im


def snapshot(m,d,ids,q,x0,axes=(0,2),y0=0):
    d.qpos[:]=q
    mj.mj_fwdPosition(m,d)
    return capsules(m,d,ids,list(axes),[x0,y0])


def stamp(im,t,wording="REPLAY",sublabel=""):
    slash(im,1494,-2,500,94,navy,29)
    cv.circle(im,(1546,45),8,RED,-1,AA)
    typefit(im,wording,1572,45,24,white,width=151)
    typefit(im,f"{t:05.2f} s",1864,45,31,gold,1.,"BlackItalic")
    if sublabel:
        chip(im,sublabel,1510,112,384,white,navy,22)


def flight_image(task,poses,x,dt,bar,i,athlete_name,color,detail=None,heading=None,
                 origin=None,lab=False):
    where,h=bar["x"],bar["height"]
    s=232 if task=="cat" else 223
    base=824
    anchor=960 if origin is None else origin
    im=turf(0,anchor,s,base)
    x0=anchor-s*where
    if bar["jump"]:
        for f in range(max(0,bar["off"]-round(.1/dt)),min(i+1,bar["land"]+1),max(1,round(.028/dt))):
            y=float(poses[f][0,:,1].mean())
            q=point((x0+s*x[f],base-s*y))
            cv.circle(im,q,6,navy,-1,AA)
            cv.circle(im,q,4,white,-1,AA)
    status="hit" if 0<=bar["hit"]<i else ("clear" if 0<=bar["passed"]<=i else None)
    p=poses[i]*[s,-s]+[x0,base]
    athlete(im,task,p,color,s,base,x0+s*x[i],i*dt)
    draw_bar(im,anchor,base,h,s,status,True)
    marque(im,heading or "HIGH HURDLES")
    stamp(im,i*dt,"SLOW MOTION" if not lab else "REPLAY",detail or "")
    chip(im,athlete_name.upper(),48,167,292,color,navy,26)
    chip(im,f"BAR  {bar['bar']:02d}",48,218,172,white,navy)
    if bar["jump"]:
        board(im,"Clean jump","RULING",70,MINT)
        board(im,f"{bar['flight']:.2f} s","TIME IN FLIGHT",516)
        board(im,f"{100*bar['gap']:.0f} cm","PEAK FLOOR GAP",956)
        board(im,f"{bar['apex']:.2f} m","TORSO APEX",1428)
    else:
        board(im,"Contact" if bar["hit"]>=0 else "No jump","RULING",70,RED)
        board(im,f"{100*h:.0f} cm","HURDLE",516)
        board(im,f"{where:.0f} m","AT DISTANCE",956)
        board(im,FORMS[task],"BODY",1428)
    return im
