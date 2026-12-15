"""Small, deterministic typesetting helpers for the field report."""
from pathlib import Path
import sys
from math import ceil
from io import BytesIO
from PIL import Image
from html import escape

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/".report-deps"))
from reportlab import rl_config
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Binary streams keep the portable report compact. All text, charts and
# table rules stay vector objects. Film masters are distributed separately.
rl_config.useA85 = 0
W,H=A4
M=40
CW=W-2*M
NAVY="#081C3B"
DARK="#0E2A50"
INK="#102746"
GREY="#435D78"
BLUE="#006F91"
CYAN="#51D9FF"
PLUM="#733DA6"
VIOLET="#C694F9"
GOLD="#FFCD41"
RUST="#AD4014"
ORANGE="#FF8351"
TEAL="#006B60"
PAPER="#FFFFFF"
PALE="#EEF5FA"
MUTE="#C9D8E7"
QUIET="#E1EAF2"
MAIN="Lato"
HEAVY="Black"
SLANT="Slant"
BOLD="Bold"
for alias,suffix in ((MAIN,"Regular"),(HEAVY,"Black"),(SLANT,"BlackItalic"),(BOLD,"Bold")):
    pdfmetrics.registerFont(TTFont(alias,str(ROOT/"stadium/fonts"/f"Lato-{suffix}.ttf")))
pdfmetrics.registerFontFamily(MAIN,normal=MAIN,bold=BOLD,italic=SLANT,boldItalic=SLANT)


def path(filename):
    return str(ROOT/filename)


def size(s,style,pt):
    return pdfmetrics.stringWidth(str(s),style,pt)


class Page:
    def __init__(self,file):
        file.parent.mkdir(parents=True,exist_ok=True)
        self.c=Canvas(str(file),pagesize=A4,pageCompression=1,invariant=1)
        self.c.setTitle("How high is high enough? | The Impossible Olympics")
        self.c.setAuthor("The Impossible Olympics")
        self.c.setSubject("Course project supplement. Specialist events and controlled tests of height sensing.")
        self.index=0

    def box(self,x,y,w,h,col):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x,H-y-h,w,h,fill=1,stroke=0)

    def circle(self,x,y,r,col):
        self.c.setFillColor(HexColor(col))
        self.c.circle(x,H-y,r,fill=1,stroke=0)

    def line(self,x,y,u,v,col=QUIET,lw=.8,dash=None):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(lw)
        self.c.setDash(dash or [])
        self.c.line(x,H-y,u,H-v)
        self.c.setDash([])

    def text(self,x,y,s,pt=11,style=MAIN,col=INK,anchor=0,w=None):
        s=str(s)
        length=size(s,style,pt)
        start=x-anchor*length
        if w is not None and length>w+.2:
            raise ValueError(("text too long",self.index,s,length,w))
        if start<-.01 or start+length>W+.01:
            raise ValueError(("outside page",self.index,s,start,length))
        self.c.setFont(style,pt)
        self.c.setFillColor(HexColor(col))
        self.c.drawString(start,H-y,s)
        return length

    def para(self,y,s,x=M,w=CW,pt=11.3,lead=15.8,col=INK,font=MAIN,limit=790):
        st=ParagraphStyle(name="body",fontName=font,fontSize=pt,leading=lead,
                         textColor=HexColor(col),spaceAfter=0,splitLongWords=False)
        p=Paragraph(s,st)
        _,h=p.wrap(w,2000)
        if y+h>limit:
            raise ValueError(("paragraph too high",self.index,s[:70],y,h,limit))
        p.drawOn(self.c,x,H-y-h)
        return y+h

    def image(self,y,fn,x=M,w=CW):
        # Only size the embedded print copy. Preserve original JPEG data
        # when already at or below 300 dpi and keep coloured text at 4:4:4.
        with Image.open(ROOT/fn) as im:
            height=w*im.height/im.width
            limit=ceil(300*w/72)
            asset=path(fn)
            if im.width>limit or im.format!="JPEG":
                if "A" in im.getbands():
                    sheet=Image.new("RGB", im.size, "white")
                    sheet.paste(im,mask=im.getchannel("A"))
                else:
                    sheet=im.convert("RGB")
                sheet.thumbnail((limit,ceil(300*height/72)),Image.Resampling.LANCZOS)
                buf=BytesIO()
                sheet.save(buf,"JPEG",quality=93,subsampling=0,optimize=True)
                buf.seek(0)
                asset=ImageReader(buf)
        self.c.drawImage(asset,x,H-y-height,w,height,preserveAspectRatio=True)
        return y+height

    def brand(self,x,y,scale=1.,light=False):
        c=self.c
        for i,colour in enumerate([ORANGE,CYAN,VIOLET]):
            c.setFillColor(HexColor(colour))
            a=x+i*12*scale
            p=c.beginPath()
            p.moveTo(a,H-y-17*scale)
            p.lineTo(a+8*scale,H-y-17*scale)
            p.lineTo(a+16*scale,H-y)
            p.lineTo(a+8*scale,H-y)
            p.close()
            c.drawPath(p,stroke=0,fill=1)
        self.text(x+48*scale,y+14*scale,"THE IMPOSSIBLE OLYMPICS",12.5*scale,SLANT,PAPER if light else NAVY)

    def begin(self,tag,title,standfirst=None):
        self.index+=1
        self.c.bookmarkPage(str(self.index))
        self.c.addOutlineEntry(title,str(self.index))
        self.box(0,0,W,44,NAVY)
        self.brand(M,14,.82,True)
        self.text(W-M,27,tag.upper(),9.2,HEAVY,GOLD,1,w=230)
        self.text(M,88,title,27,HEAVY,NAVY,w=CW)
        if not standfirst:
            return 111
        return self.para(101,standfirst,pt=12.3,lead=16.7,col=GREY)+17

    def end(self,dark=False):
        col=MUTE if dark else GREY
        self.line(M,800,W-M,800,GREY if dark else QUIET)
        self.text(M,818,"FIELD REPORT     /     DEVELOPMENT EXHIBITION     /     20 s",8.6,HEAVY,col)
        self.text(W-M,818,f"{self.index:02d}",10.5,HEAVY,GOLD if dark else BLUE,1)
        self.c.showPage()

    def heading(self,y,s):
        self.text(M,y+14,s,15.1,HEAVY,NAVY,w=CW)
        return y+23

    def note(self,y,s):
        return self.para(y,s,pt=9.7,lead=13.3,col=GREY)

    def callout(self,y,head,copy):
        st=ParagraphStyle(name="callout",fontName=MAIN,fontSize=10.8,leading=14.1,textColor=HexColor(INK))
        body=Paragraph(copy,st)
        _,h=body.wrap(CW-30,1000)
        if y+h+42>790:
            raise ValueError(("callout",head,y,h))
        self.box(M,y,CW,h+42,PALE)
        self.box(M,y,3,h+42,BLUE)
        self.text(M+15,y+18,head,11.4,HEAVY,BLUE,w=CW-28)
        body.drawOn(self.c,M+15,H-y-28-h)
        return y+h+42

    def table(self,y,headers,body,widths,*,pt=10.4,step=22,emph=(),left=(0,),header_size=9.2):
        assert len(headers)==len(widths) and all(len(row)==len(headers) for row in body)
        widths=[k*CW/sum(widths) for k in widths]
        for i,row in enumerate([headers,*body]):
            top=y+i*step
            bold=i==0 or (i-1) in emph
            if i==0 or bold or i%2==0:
                colour=DARK if not i else "#E5F5FA" if bold else "#F3F7FB"
                self.box(M,top,CW,step,colour)
            x=M
            for j,(a,w) in enumerate(zip(row,widths)):
                lead=j in left
                style=HEAVY if not i else BOLD if lead or bold else MAIN
                typ=header_size if not i else pt
                col=PAPER if not i else BLUE if bold else INK
                self.text(x+7 if lead else x+w-7,top+step/2+typ*.34,str(a),typ,style,col,0 if lead else 1,w=w-13)
                x+=w
        bottom=y+(len(body)+1)*step
        if bottom>790:
            raise ValueError(("table",self.index,bottom))
        self.line(M,bottom,W-M,bottom)
        return bottom

    def link(self,x,y,title,url):
        w=self.text(x,y,title,10.6,BOLD,BLUE)
        self.line(x,y+1.8,x+w,y+1.8,BLUE,.5)
        self.c.linkURL(url,(x,H-y-3,x+w,H-y+11),relative=0,thickness=0)
        return x+w

    def finish(self):
        self.c.save()

