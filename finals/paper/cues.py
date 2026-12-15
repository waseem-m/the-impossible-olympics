"""Printable running order, rehearsal text and questions from the offline player."""
import argparse
from pathlib import Path
import json
import re
from reportlab.pdfbase import pdfmetrics as ft
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor as C
from reportlab.pdfgen import canvas

ROOT=Path(__file__).resolve().parents[1]
FONT=ROOT/'stadium'/'fonts'
PROOFS=ROOT/'generated'/'chapters'
NAVY,INDIGO,BLUE,GRAY,LIGHT,DIM='#071E3C','#333E68','#00637A','#344C67','#D7E6EE','#EDF5F8'
AMBER,AQUA,PURPLE='#FF7239','#32DBF8','#D792FC'
W,H=A4
X=33
R=W-X
for weight in ('Regular','Black','Heavy','BlackItalic','Bold'):
    ft.registerFont(TTFont(weight,str(FONT/('Lato-'+weight+'.ttf'))))
def w(text,sz,face='Regular'):
    return ft.stringWidth(text,face,sz)

def label(x,top,text,sz=11,face='Regular',color=NAVY,maxwidth=None,right=False):
    wide=w(text,sz,face)
    if maxwidth:
        assert maxwidth>=wide,(text,wide,maxwidth)
    if right:
        x-=wide
    assert x>11 and x+wide<W-9 and top+sz<H,(text,x,x+wide,top)
    for char in set(text):
        assert ord(char) in ft.getFont(face).face.charWidths,char
    c.setFillColor(C(color))
    c.setFont(face,sz)
    c.drawString(x,H-top,text)
def bar(x,y,width,height,color):
    c.setFillColor(C(color))
    c.rect(x,H-y-height,width,height,stroke=0,fill=1)
def para(text,x,top,room,sz=11.35,face='Regular',color=NAVY,leading=1.32):
    line=''
    for word in text.split()+['']:
        nxt=(line+' '+word).strip()
        if not word or w(nxt,sz,face)>room:
            label(x,top,line,sz,face,color,room)
            top+=sz*leading
            line=word
        else:
            line=nxt
    return top
def heading(number,group,title):
    bar(0,0,W,88,NAVY)
    for i,color in enumerate((AMBER,AQUA,PURPLE)):
        a=X+2+i*10
        c.setFillColor(C(color))
        path=c.beginPath()
        path.moveTo(a,H-32)
        for dx,dy in ((6,0),(12,15),(6,15)):
            path.lineTo(a+dx,H-32+dy)
        path.close()
        c.drawPath(path,fill=1,stroke=0)
    label(X+42,29,'THE IMPOSSIBLE OLYMPICS',11,'BlackItalic','#FFFFFF')
    label(R,29,group,10,'Black',AQUA,255,True)
    label(X,67,title,23.5,'Black','#FFFFFF',R-X)
    bar(X,H-42,R-X,1,LIGHT)
    label(X,H-24,'THE IMPOSSIBLE OLYMPICS      /      PRESENTER NOTES',8.8,'Heavy',GRAY)
    label(R,H-24,str(number).zfill(2)+'    /    07',9,'Black',BLUE,right=True)
    c.bookmarkPage('p'+str(number))
    c.addOutlineEntry(title,'p'+str(number))
def close(y):
    print(c.getPageNumber(),'used to',round(y,1),'pt')
    assert y<=H-52
    c.showPage()

CUES={
 'growth':('First steps','Press Enter. Watch Blitz learn on the same starting pose.'),
 'camps':('Pick a champion','Hands up.    1   Blitz       2   Atlas       3   Jolt'),
 'earth':('The Qualifier','Watch the horn at 12.8 s. Independent lanes, common clock.'),
 'body':('The decision','Pose, velocity, physics and time. Six commands. Reward is Δx.'),
 'loophole':('Does this count?','A handpicked bonus. Inverted travel still earns credit.'),
 'practice':('Equal practice','Click Next change. Lanes 1 and 6 exchange worlds.'),
 'ppo':('Why PPO?','Return, advantage, density ratio. Two different kinds of clipping.'),
 'choice':('Back a method','Poll the room. Press 1 to 4 before the race.'),
 'methods':('The algorithm race','Same starting pose and simulation budget.'),
 'learn':('Five training seeds','PPO won all 15 comparisons. It used more optimizer steps.'),
 'spread':('Exploration','Distinguish starting noise from mean actions at deployment.'),
 'moon':('Moon Bounce','Watch the landing and the ghost. Gravity falls to 40%.'),
 'butter':('Butter Track','The foot slips. Does the torso lose speed?'),
 'sleepy':('Sleepy Leg','35% rear drive. The three front motors keep full power.'),
 'vote':('Choose the Medley','Press 1 for Moon first or 2 for ice first. Then press Right.'),
 'finale':('The Medley','Heat by metres. Championship by total points.'),
 'pairs':('Eight trios','Earth first. Count independent pairs and show the spread.'),
 'mirror':('Reverse the change','Match time in each world. Subtract the fixed-world gap.'),
 'swap':('One state, two policies','Hold the incoming pose and motion fixed. Watch four copies.'),
 'swaplab':('The handoffs','Read across a row. A deficit can narrow without a win.'),
 'repeat':('A fresh test','Separate the discovery from the 16 new pairs.'),
 'stride':('A second body','Which foot is leading and carrying the load?'),
 'finish':('Conclusion','Reserve 40 s for questions. Press C for the evidence.'),
}

def quick(rows):
    heading(1,'15 MINUTES     /     RUNNING ORDER','Start the clock with the first film')
    label(X,111,'F    Fullscreen       →    Next       ←    Back       Space    Pause film       M    Sound       N    Project notes',10.2,'Heavy',BLUE,R-X)
    top=143
    label(X,top,'START',8.5,'Black',GRAY)
    label(X+49,top,'CHAPTER',8.5,'Black',GRAY)
    label(X+182,top,'CUE',8.5,'Black',GRAY)
    label(R,top,'FILM',8.5,'Black',GRAY,right=True)
    assert list(CUES)==[r['id'] for r in rows]
    for i,r in enumerate(rows):
        k=r['id']
        special=k in ('camps','practice','choice','vote')
        title,detail=CUES[k]
        if i in (0,5,9,14,19):
            top+=3
            bar(X,top+4,R-X,1.3,NAVY)
        top+=22.3
        if special:
            bar(X-4,top-14,R-X+8,20,'#E1F7FC')
            bar(X-4,top-14,2.8,20,BLUE)
        label(X,top,r['time'].split('–')[0],10.2,'Black',BLUE)
        label(X+49,top,title,10.2,'Heavy',NAVY,128)
        label(X+182,top,detail,9.75,'Bold' if special else 'Regular',NAVY,300)
        if r['seconds']:
            label(R,top,f"{r['seconds']:.1f} s",9.3,'Heavy',GRAY,right=True)
    bar(X,top+11,R-X,1,LIGHT)
    label(X,top+32,'14:20',10.2,'Black',BLUE)
    label(X+49,top+32,'Questions',10.2,'Heavy',NAVY)
    label(X+182,top+32,'Return to the conclusion by 15:00.',10.2)
    label(X,top+61,'If you run short, use C to skip the bonus heat and jump to practice.',11.3,'Heavy',NAVY)
    y=para('Speak over the films. Each holds on its final frame. For a standalone competition, open cup-moon.mp4 or cup-ice.mp4 in stadium/video. Both cuts last 2 min 7.8 s.',X,top+80,R-X,10.3,'Regular',GRAY)
    close(y)
def script(n,rows,title):
    heading(n,rows[0]['time'].split('–')[0]+'    TO    '+rows[-1]['time'].split('–')[1],title)
    top=113
    for i,r in enumerate(rows):
        bar(X,top-4,3,16,'#0086A1' if r['seconds'] else NAVY)
        label(X+11,top+8,r['time'],10.8,'Black',BLUE,91)
        title=re.sub(r'^\d\d\s+','',r['title']).replace('   /   ','  /  ')
        label(X+104,top+8,title,13.5,'Black',NAVY,376)
        if r['seconds']:
            label(R,top+8,f"{r['seconds']:.1f} s",10,'Black',BLUE,right=True)
        top=para(r['body'],X+11,top+29,R-X-11,11.6,leading=1.31)
        if r['tip']:
            top=para(r['tip'],X+11,top+2,R-X-11,10,'Bold',GRAY,1.23)
        if i+1<len(rows):
            bar(X,top+5,R-X,.65,LIGHT)
            top+=23
    close(top)
def questions(notes):
    heading(7,'QUESTIONS     /     AFTER THE FINISH','What can the evidence support?')
    top=116
    for q,a in notes['qas']:
        label(X,top,q,13.5,'Black',BLUE,R-X)
        top=para(a,X,top+17,R-X,10.9,leading=1.25)+11
    bar(X,top,R-X,1,NAVY)
    label(X,top+27,'Before the audience arrives',14,'Black',NAVY)
    top+=49
    for k in ('note','quick'):
        top=para(notes[k],X,top,R-X,10.8,'Regular',GRAY)+7
    close(top)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development',action='store_true')
    a=p.parse_args()
    src=json.loads((PROOFS/'notes.json').read_text())
    if not a.development:
        assert (ROOT/'classroom'/'SPEAKER.md').exists() and (ROOT/'stadium/video/stride.mp4').exists()
    c=canvas.Canvas(str((PROOFS if a.development else ROOT/'classroom')/'Presenter.pdf'),pagesize=A4,invariant=1)
    c.setTitle('The Impossible Olympics • Presenter notes')
    c.setAuthor('The Impossible Olympics')
    rows=src['rows']
    quick(rows)
    for i,(lo,hi,title) in enumerate(((0,5,'A race and an unexpected shortcut'),(5,9,'Why choose a Gaussian policy and PPO?'),
                       (9,14,'From exploration to changing physics'),(14,19,'A race winner and a research result'),
                       (19,23,'What changed, and did it repeat?'))):
        script(i+2,rows[lo:hi],title)
    questions(src)
    c.save()
