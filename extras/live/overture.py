"""Opening question for a 90-second demonstration, on the filmed cat approach."""
import argparse
import cv2 as cv
from practice import OUT, ROOT, sha
from measure import spec
from lens_extra import (COLD, athlete, chip, colors, draw_bar, gold, ink, navy,
                        slash, turf, typefit as txt, white)
from bar_film import RunFilm
from marker import DECISIONS
from movies_extra import encode

COUNT=226
SHOTS=(0,32,91,152,219)


class Opening:
    def __init__(self):
        self.clip=clip=RunFilm(OUT/"examples"/DECISIONS["cat"],"cat",81001)
        bar=clip.rows["high"]
        assert bar["height_cm"]=="40" and bar["reading_cm"]=="40" and bar["jump"]=="1"
        assert clip.dt==.01
        cross=clip.times["high"]["cross"]
        # At .5x, one physics interval corresponds to one video frame.
        self.ticks=list(range(cross-41,cross))+[cross]*(COUNT-41)
        self.evidence=dict(source=clip.modelname,task=clip.task,key=clip.key,
                           weights=sha(spec(clip.task,clip.modelname)[0]),
                           branch="high",digest=bar["digest"],ticks=self.ticks,dt=clip.dt)
        self.line=float(bar["bar"])
        self.base=820
        self.scale=363
        self.anchor=1424

    def frame(self,i):
        k=self.ticks[i]
        clip=self.clip
        g,s,a=self.base,self.scale,self.anchor
        x=float(clip.positions["high"][k,0]-clip.env.x0)
        # Follow until the torso reaches the box, then hold the actual crossing.
        cx=a-min(max(self.line-x,0)*s*.24,149.)
        origin=cx-s*x
        box=origin+s*self.line
        scene=turf(0,box,s,g)
        p=clip.get_pose("high",k)*[s,-s]+[origin,g]
        athlete(scene,clip.task,p,colors[2],s,g,cx,k*clip.dt)
        draw_bar(scene,box,g,.4,s)
        slash(scene,-240,-3,1353,1090,gold,222)
        slash(scene,-240,-3,1342,1090,ink("103560"),222)
        slash(scene,-240,-3,1326,1090,navy,222)
        for j,color in enumerate(colors):
            slash(scene,62+32*j,75,52,55,color,25)
        txt(scene,"THE IMPOSSIBLE OLYMPICS",197,103,40,white,face="BlackItalic",width=705)
        chip(scene,"DEVELOPMENT EXHIBITION",66,177,459,navy,gold,26)
        for j,(line,color) in enumerate(zip(("HOW HIGH","IS HIGH","ENOUGH?"),(white,white,gold))):
            txt(scene,line,69,375+j*151,155,color,face="BlackItalic",width=833-j*34)
        txt(scene,"One policy per body. Three heights.",72,842,39,COLD,face="Heavy",width=768)
        for j,h in enumerate((12,26,40)):
            on=i>=55+j*21
            chip(scene,f"{h} cm",62+j*230,934,218,navy if on else COLD,colors[j] if on else ink("183860"),29)
        slash(scene,1464,-4,507,98,navy,37)
        txt(scene,"HALF SPEED" if i<41 else "AT THE CROSSING",1700,44,32,white,.5,"BlackItalic",395)
        txt(scene,"FIRST BAR     /     START 81001",1430,999,32,white,.5,"BlackItalic",797)
        return scene


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    a=p.parse_args()
    scene=Opening()
    try:
        if a.preview:
            for i in SHOTS:
                assert cv.imwrite(str(ROOT/"logs"/f"overture-{i:03}.jpg"),scene.frame(i))
        else:
            encode("overture",COUNT,scene.frame,[(0,"intro"),(55,"tick"),(76,"tick"),(97,"go")],
                   stills=SHOTS,evidence=scene.evidence)
    finally:
        scene.clip.env.close()


if __name__=="__main__":
    main()
