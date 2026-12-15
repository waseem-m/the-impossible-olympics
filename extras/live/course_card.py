"""Set the physical height of each obstacle at the start. No control during a race."""
import cv2 as cv
from lens_extra import typefit as txt,navy,white,COLD,gold,slash,MINT,draw_bar,AA,NIGHT

STAIRS=(12,26,40,12,40,26,40)
PRESETS=(("L","12 cm",12),("M","26 cm",26),("H","40 cm",40))
# Match these rectangles to the card's drawing coordinates.
LEFT=277
WIDTH=202
FLOOR=678
SCALE=5


class Editor:
    def __init__(self,pattern):
        assert len(pattern)==7
        self.h=list(pattern)
        self.which=0

    def key(self,k):
        if k=="space":
            return tuple(self.h)
        if k=="escape":
            return ()
        if k in ("left","right"):
            self.which=(self.which+(1 if k=="right" else -1))%7
        elif k in ("up","down"):
            self.h[self.which]=min(55,max(5,self.h[self.which]+(1 if k=="up" else -1)))
        elif k in tuple("1234567"):
            self.which=int(k)-1
        elif k=="r":
            self.h=list(STAIRS)
        else:
            for key,_,value in PRESETS:
                if k==key.lower():
                    self.h[self.which]=value
        return None

    def click(self,x,y):
        if LEFT<=x<LEFT+7*WIDTH and 330<=y<=775:
            self.which=(x-LEFT)//WIDTH
            if FLOOR-55*SCALE<=y<=FLOOR:
                self.h[self.which]=min(55,max(5,round((FLOOR-y)/SCALE)))
        if 804<=y<=866:
            for j,k in enumerate(("l","m","h","r","space")):
                if 248+j*282<=x<248+j*282+265:
                    return self.key(k)
        return None

    def paint(self,im,seconds):
        # Keep the stadium visible and remove the underlying hotkeys and
        # event tab labels so the editor has a single set of instructions.
        blur=cv.resize(im,(192,108),interpolation=cv.INTER_AREA)
        blur=cv.GaussianBlur(blur,(13,13),2.2)
        im[:]=cv.convertScaleAbs(cv.resize(blur,(1920,1080)),alpha=.52)
        im[102:978,148:1772]=navy
        im[102:109,148:1772]=gold
        slash(im,188,149,1018,79,gold,31)
        txt(im,"DESIGN A COURSE",245,187,49,navy,face="BlackItalic")
        txt(im,"7 SOLID BARS" if seconds==20 else "REPEAT EVERY 7 BARS",1680,187,29,MINT,1)
        txt(im,"Set each height before the start. All three lanes will use this track.",
            222,276,30,white,face="Heavy")
        txt(im,"5 TO 55 CM",1680,276,25,COLD,1)
        past=LEFT+WIDTH*7
        j=self.which
        im[329:775,LEFT+j*WIDTH+2:LEFT+(j+1)*WIDTH-2]=(103,58,25)
        for cm in (0,10,20,30,40,50):
            y=FLOOR-cm*SCALE
            cv.line(im,(LEFT,y),(past,y),white if not cm else (118,87,52),2 if not cm else 1,AA)
            txt(im,str(cm),LEFT-22,y,23,COLD,1)
        for i,h in enumerate(self.h):
            x=LEFT+WIDTH*i+WIDTH//2
            txt(im,"BAR "+str(i+1),x,362,24,gold if i==j else COLD,.5,"BlackItalic")
            draw_bar(im,x,FLOOR,h/100,SCALE*100)
            txt(im,f"{h} cm",x,730,39,gold if i==j else white,.5,"Black")
            if i==j:
                cv.rectangle(im,(x-98,329),(x+98,774),gold,3,AA)
        for i,(key,name,_) in enumerate((*PRESETS,("R","Steps",0),("Enter","Apply",0))):
            x=248+i*282
            slash(im,x,804,265,62,MINT if i==4 else (101,57,24),18)
            txt(im,key+"   "+name,x+131,834,26,navy if i==4 else white,.5,"BlackItalic")
        txt(im,"Click a height   /   1–7 or ← →   Choose bar   /   ↑ ↓   Change by 1 cm   /   Esc   Cancel",
            960,915,26,COLD,.5,"Heavy",1480)

