"""A fourth lane for algorithms. One declared comparison seed on the same slippery track."""
from broadcast import (np, W, H, json, navy, white, gold, colors, ink, text, slash, rank,
                       centimetres, background, runner, dolly, traces, PERCENT, Path)

LABELS=("REINFORCE","WITH BASELINE","ONE-STEP AC","PPO + GAE")
TINTS=(ink("ff8c55"),ink("4fe2ff"),ink("dda1ff"),ink("c0f579"))


class Methods:
    key="methods"
    chapter=0
    ghost=swap=replay=False
    actors=range(4)

    def __init__(self):
        self.record=json.loads(Path("cache/methods.json").read_text())
        self.data=dict(np.load("cache/methods.npz"))
        self.dist=self.data["x"]
        self.cam,self.scale=dolly(self.dist)
        self.worlds=self.data["tape"].repeat(5)
        self.changes=np.flatnonzero(np.diff(self.worlds))+1

    def frame(self,t,start=0,end=0):
        im=np.empty((H,W,3),np.uint8)
        k=self.worlds[min(t,1279)]
        s,cam=self.scale[t],self.cam[t]
        bases=background(im,k,cam,s,t,4,False)
        places=rank(centimetres(self.dist[:,t]))
        for i,base in enumerate(bases):
            col=TINTS[i]
            if k:
                traces(im,self.data,i,t,base,cam,s,k,col)
            x,p=runner(im,self.data,i,t,base,cam,s,col,k)
            left=round(x-327-1.05*s)
            if left<14:
                left=round(x+1.12*s)
            y=base-79
            slash(im,left,y,318,46)
            text(im,str(places[i]) if t else "–",left+24,y+23,21,gold,.5)
            text(im,LABELS[i],left+44,y+23,22,col)
            text(im,f"{self.dist[i,t]:z.1f} m",left+298,y+23,20,white,1,"Heavy")
        slash(im,-90,0,987,110,navy,61)
        for i,col in enumerate(TINTS):
            slash(im,30+33*i,20,52,57,col,29)
        text(im,"THE ALGORITHM RACE",192,35,42)
        text(im,"786,432 STEPS EACH    /    ONE TRAINING SEED",192,76,26,gold)
        slash(im,1500,0,470,70,navy,32)
        text(im,"RACE TIME",1557,34,21,gold)
        text(im,f"{t/100:05.2f} s",1888,34,35,white,1,"Black")
        if start>75:
            slash(im,168,142,1584,217,navy,84)
            text(im,"SAME PRACTICE    /    FOUR LEARNERS",960,188,25,gold,.5)
            text(im,"WHICH UPDATE GOES FARTHEST?",960,245,58,white,.5)
            text(im,"One slippery race. All four start in the same pose.",960,312,29,white,.5,"Heavy")
        elif start:
            slash(im,782,180,356,128,navy,62)
            text(im,str((start+24)//25),960,242,94,gold,.5)
        elif end:
            slash(im,118,142,1684,194,navy,85)
            text(im,"ONE HEAT    /    WHICH RESULT WILL REPEAT ACROSS SEEDS?",960,185,27,gold,.5)
            for n,i in enumerate(np.argsort(places,kind="stable")):
                cx=420+360*n
                text(im,str(places[i])+"   "+LABELS[i],cx,240,30,TINTS[i],.5)
                text(im,f"{self.dist[i,t]:z.2f} m",cx,290,28,white,.5,"Heavy")
        else:
            title=f"GRIP    {PERCENT[2]}%" if k else "DRY TRACK"
            slash(im,777,140,366,64,navy,25)
            text(im,title,960,172,31,gold,.5)
        return im
