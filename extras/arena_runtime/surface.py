"""Side-on stadium with horizontally periodic texture and fixed-scale clock type."""
from functools import lru_cache
import math
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from art27 import AA, font, navy, gold, white, ink
from track import layers, tile, pool_background, BASES, LANE, TOP, WIDTH, DARK

RAIL = TOP + 3*LANE
PIXELS_PER_METRE = 106.  # source texture scale, as in Stadium 2.7


@lru_cache(28)
def strip(k, width):
    """Pre-filter a *single* repeated period. Never resample a full-screen affine map."""
    source = layers(k)[2]
    level = 1 if width > 490 else 2 if width > 205 else 4
    if level > 1:
        source = mip(k,level)
    return cv.resize(source,(width,source.shape[0]),interpolation=cv.INTER_LINEAR)


@lru_cache(10)
def mip(k, divisor):
    src = layers(k)[2]
    return cv.resize(src,(src.shape[1]//divisor,src.shape[0]),interpolation=cv.INTER_AREA)


def ground(dst, k, left, s):
    # The phase always uses world metres, even as the mip level changes.
    original = layers(k)[2].shape[1]
    repeat = max(1,round(s*original/PIXELS_PER_METRE))
    offset = round(((left*PIXELS_PER_METRE) % original)*repeat/original)
    patch = strip(k,repeat)[:dst.shape[0]]
    n = min(repeat,WIDTH)
    tile(dst[:,:n], patch, offset)
    while n < WIDTH:  # copy adjacent runs with no overlap
        width = min(n,WIDTH-n)
        dst[:,n:n+width] = dst[:,:width]
        n += width


@lru_cache(100)
def glyph(c,size,fg,bg,face):
    # A stable baseline without reshaping a new label for each hundredth.
    f = font(size,face)
    w = max(1,round(f.getlength(c)))
    h = size+6
    patch = Image.new("RGB",(w,h),bg)
    ImageDraw.Draw(patch).text((0,round(h/2 + .35*size)),c,font=f,anchor="ls",fill=fg)
    return np.asarray(patch)


def digits(im,txt,x,y,size,fg=white,bg=navy,align=0.,face="Black"):
    chars = [glyph(c,size,fg,bg,face) for c in txt]
    x = int(x - align*sum(obj.shape[1] for obj in chars))
    y = round(y - (size+6)/2)
    for obj in chars:
        h,w = obj.shape[:2]
        if 0 <= x <= im.shape[1]-w and 0 <= y <= im.shape[0]-h:
            im[y:y+h,x:x+w] = obj
        x += w


def scene(im,k,left,s,sec,pool):
    sky,rail,_ = layers(k)
    cam = left+1100/s
    origin = -left*s
    tile(im[119:340],sky[119:],24+cam*.35)
    tile(im[340:TOP],rail,cam*11)
    floor = im[TOP:RAIL]
    if pool:
        floor[:] = pool_background()
    else:
        ground(floor,k,left,s)
    if k in (1,2,4):
        for j in range(46):
            x = int((j*945.63-sec*(20+3*(j%9)))%WIDTH)
            y = int((j*423.71+sec*(8+j%8))%330)
            if j%6:
                cv.circle(im,(x,y),1,white,-1,AA)
            else:
                cv.drawMarker(im,(x,y),white,cv.MARKER_CROSS,round(10+3*math.sin(sec*7+j)),1,AA)
    cv.rectangle(im,(0,RAIL),(WIDTH-1,977),DARK,-1)
    cv.rectangle(im,(0,978),(WIDTH-1,1079),navy,-1)
    for j in range(4):
        y = TOP + j*LANE
        if pool:
            cv.rectangle(im,(0,y-5),(WIDTH-1,y+4),ink("073c68"),-1)
            floats = im[y-3:y+3]
            pitch = 32
            phase = round(-origin) % pitch
            tile(floats[:,:pitch],rope(),phase)
            while pitch < WIDTH:
                w = min(pitch,WIDTH-pitch)
                floats[:,pitch:pitch+w] = floats[:,:w]
                pitch += w
        else:
            cv.rectangle(im,(0,y-1),(WIDTH-1,y+1),ink("fff3e6"),-1)
    step = 5 if s >= 22 else 10 if s >= 10 else 20 if s >= 5 else 50 if s >= 2 else 100
    for m in range(math.floor((left-3)/step)*step,math.ceil((left+WIDTH/s+3)/step)*step,step):
        x = round((m-left)*s)
        if x < 276 or x > 1930:
            continue
        if m == 0:
            cv.line(im,(x,TOP+2),(x,RAIL-2),white,5,AA)
        else:
            for y in BASES:
                cv.line(im,(x-3,y-61),(x+3,y-82),white,3,AA)
                if s>30:
                    xx = round(x-step*s/2)
                    cv.line(im,(xx-2,y-66),(xx+2,y-76),white,2,AA)
        if 358<x<1872:
            digits(im,f"{m} m",x,961,21,gold if not m else white,DARK,.5)


@lru_cache(1)
def rope():
    tile = np.empty((6,32,3),np.uint8)
    tile[:] = ink("073c68")
    tile[:,:13] = white
    tile[:,16:29] = gold
    return tile
