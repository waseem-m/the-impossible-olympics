"""An unscored, explicitly selected reward failure. No test start or altered trajectory."""
from pathlib import Path
import json
import csv
import argparse
import subprocess
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d

from protocol import ROOT, digest, CAMPS
from arena import script
from actors import actor
from batch import location, write_json
from credit import CASE, CASE_KEY
from film import cache, capture
from movie import mixdown
from art import background, runner, navy, gold, white, colors, text, slash, W,H
from broadcast import Heat, rolling_speed, airtime
from optics import dolly
from finish import VID, OUT, decoded, probe

NAME="loophole"
FILM=VID/(NAME+".mp4")
DOCKET=Path("cache/loophole.json")
SAMPLES=(18,110,154,226,251,312,475,731,829,914,995,1000,1139,1218,1320)


def capture_show():
    tape=script(2,2)
    files=[location("study",CASE,c)/'1024.pt' for c in CAMPS]
    tracks=[capture(CASE_KEY,actor(path),tape) for path in files]
    readings=[]
    for row in tracks:
        mask=np.cos(row["q"][1:,2])<0
        travel=np.diff(row['x'])
        assert abs(travel[mask].sum()+travel[~mask].sum()-row['x'][-1])<1e-12
        readings.append(dict(seconds=mask.sum()/100,upside_down=travel[mask].sum(),
                             upright=travel[~mask].sum(),metres=row["x"][-1]))
        np.testing.assert_array_equal(row['q'][0],tracks[0]['q'][0])
    record=cache(NAME,tracks,tape,CASE_KEY,0,256,files,selected_for_inversion=True,
                 camp_seed=CASE,readings=readings)
    write_json(DOCKET,record)
    print(readings,flush=True)


class Example(Heat):
    def __init__(self,detail=False):
        self.data=dict(np.load("cache/loophole.npz"))
        self.record=json.loads(DOCKET.read_text())
        self.key=NAME
        self.race=True
        self.growth=self.ghost=self.swap=False
        self.replay=detail
        self.chapter=0
        self.dist=self.data["x"]
        self.actors=[1] if detail else [0,1,2]
        self.velocity=rolling_speed(self.dist)
        self.air=airtime(self.data["contact"])
        self.changes=np.array([],int)
        self.worlds=self.data["tape"].repeat(5)
        self.cam,self.scale=dolly(self.dist)
        self.down=np.cos(self.data["q"][1,:,2])<0
        self.first=int(np.flatnonzero(self.down)[0])
        self.duration=np.cumsum(self.down)/100.
        self.gain=np.r_[0.,np.cumsum(np.diff(self.dist[1])*self.down[1:])]
        assert self.first==146 and self.duration[-1]==self.record['readings'][1]['seconds']
        assert self.record['metres'].index(max(self.record['metres']))==1
        assert abs(self.gain[-1]-self.record['readings'][1]['upside_down'])<1e-10
        if self.replay:
            self.cam=gaussian_filter1d(self.dist[1],13)+.24
            self.scale[:]=280.

    def frame(self,t,start=0,end=0):
        if not self.replay:
            return super().frame(t,start,end)
        im=np.empty((H,W,3),np.uint8)
        cam,s=self.cam[t],self.scale[t]
        background(im,2,cam,s,t,1,False)
        runner(im,self.data,1,t,913,cam,s,colors[1],2)
        self.overlay(im,t,2,start,end)
        return im

    def overlay(self,im,t,k,start,end):
        slash(im,-100,0,1050,111,navy,65)
        for i,c in enumerate(colors):
            slash(im,33+33*i,20,52,57,c,29)
        text(im,'THE IMPOSSIBLE OLYMPICS',169,35,42)
        text(im,'DOES THIS COUNT?',169,76,32,gold)
        text(im,'UNSCORED   /   SELECTED CASE',868,77,19,white,1,'Heavy')
        slash(im,1430,0,530,71,navy,33)
        text(im,'REPLAY  ½×' if self.replay else 'ALL ICE    /    25% GRIP',1486,35,22,gold)
        text(im,f'{t/100:05.2f} s',1882,35,34,white,1,'Black')
        if start:
            slash(im,356,171,1208,169,navy,57)
            text(im,'ONE RULE.  GO AS FAR AS YOU CAN.',960,227,47,white,.5)
            text(im,'Same body, same ice, different training',960,290,35,gold,.5,'Heavy')
            if start<=75:
                slash(im,890,354,140,91,navy,20)
                text(im,str((start-1)//25+1),960,400,62,gold,.5)
        elif end>300:
            slash(im,367,197,1186,123,navy,40)
            text(im,'WOULD YOU AWARD THE MEDAL?',960,257,48,gold,.5)
        elif end:
            slash(im,300,138,1318,247,navy,62)
            text(im,'THE RULEBOOK SAYS YES.',960,197,58,white,.5)
            text(im,'ATLAS',607,265,38,colors[1],.5)
            text(im,f'{self.dist[1,-1]:.2f} m in total',938,265,37,white,.5,'Heavy')
            text(im,f'{self.gain[-1]:.2f} m inverted',1286,265,37,gold,.5,'Heavy')
            text(im,'The reward paid for distance.  It never asked which way was up.',
                 960,333,29,white,.5,'Heavy')
        elif self.replay:
            slash(im,230,152,1460,158,navy,53)
            text(im,'ATLAS    /    INVERTED' if self.down[t] else 'ATLAS    /    UPRIGHT',
                 720,202,41,gold if self.down[t] else colors[1],.5)
            text(im,'Watch the torso turn over.  The distance keeps counting.',
                 720,262,29,white,.5,'Heavy')
            cv.line(im,(1170,177),(1170,286),colors[1],2,cv.LINE_AA)
            text(im,'DISTANCE SO FAR',1403,198,24,colors[1],.5,'Heavy')
            text(im,f'{self.dist[1,t]:.2f} m',1403,254,52,white,.5,'Black')
        elif t>=self.first:
            slash(im,540,152,840,127,navy,38)
            text(im,'ATLAS   /   TIME UPSIDE DOWN',960,189,25,colors[1],.5)
            text(im,f'{self.duration[t]:05.2f} s',960,238,49,gold,.5,'Black')
        elif t:
            slash(im,680,150,560,65,navy,18)
            text(im,'WATCH THE MIDDLE LANE',960,181,27,colors[1],.5)


def timeline():
    all_lanes=Example()
    up_close=Example(True)
    seq=[(all_lanes,0,i,0) for i in range(150,0,-1)]
    seq+=[(all_lanes,t,0,0) for t in range(0,1280,2)]
    seq+=[(all_lanes,1280,0,j+301) for j in range(60)]
    seq+=[(up_close,t,0,0) for t in range(50,390)]
    seq+=[(all_lanes,1280,0,j+1) for j in range(200)]
    return seq


def encode(name=NAME,builder=timeline):
    seq=builder()
    film=VID/(name+".mp4")
    assert not film.exists()
    audio=Path("cache")/(name+".wav")
    mixdown(seq,audio)
    part=Path("cache")/(name+".mp4")
    args=['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080',
          '-r','50','-i','pipe:0','-i',str(audio),'-filter_threads','1','-vf',
          'scale=out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-color_trc','bt709',
          '-colorspace','bt709','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17',
          '-c:a','aac','-b:a','192k','-movflags','+faststart',str(part)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as enc:
        prev=None
        for idx,(h,t,b,e) in enumerate(seq):
            key=(h.replay,t,(b-1)//25 if b<=75 else 4,(e>300,bool(e)))
            if key!=prev:
                im=h.frame(t,b,e)
                prev=key
            enc.stdin.write(memoryview(im))
            if not idx%250:
                print(name,idx,flush=True)
        enc.stdin.close()
        assert enc.wait()==0
    assert probe(part)[0]==len(seq)
    part.rename(film)
    audio.unlink()


def verify(name=NAME,builder=timeline,frames=SAMPLES):
    film=VID/(name+".mp4")
    n,_=probe(film)
    seq=builder()
    assert n==len(seq)
    hashes,rms,peak,samples=decoded(film,set(frames))
    assert len(hashes)==n
    errors=[]
    for i,actual in samples.items():
        h,t,b,e=seq[i]
        errors.append(float(cv.absdiff(h.frame(t,b,e),actual).mean()))
        cv.imwrite(str(OUT/f'{name}-{i}.jpg'),actual,[cv.IMWRITE_JPEG_QUALITY,94])
    assert max(errors)<7.0 and len(set(hashes))>900
    row=dict(clip=name,frames=n,seconds=n/50,rms=rms,peak=peak,unique=len(set(hashes)),
             sha256=digest(film),max_image_error=max(errors))
    (OUT/(name+'.md5')).write_text('\n'.join(hashes)+'\n')
    (OUT/(name+'.json')).write_text(json.dumps(row,indent=2))
    data=[json.loads(f.read_text()) for f in sorted(OUT.glob('*.json'))]
    with (OUT/'movies.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        writer.writeheader()
        writer.writerows(data)
    print(row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("preview","film","verify"))
    arg=p.parse_args()
    capture_show()
    OUT.mkdir(exist_ok=True,parents=True)
    if arg.task=="preview":
        seq=timeline()
        for i in SAMPLES:
            h,t,b,e=seq[i]
            assert cv.imwrite("stills/loophole-%d.jpg"%i,h.frame(t,b,e))
    else:
        if arg.task=="film":
            encode()
        verify()

