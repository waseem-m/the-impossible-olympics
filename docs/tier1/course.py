"""Build the short course report. Only ordinary public summary tables are read.

Use an existing local installation of Arial. No font files are redistributed.
Layout fails closed on overflow, missing fields, or a changed analysis population.
"""
import argparse
import csv
import html
import json
import re
import subprocess
from io import BytesIO
from pathlib import Path

from reportlab.lib.colors import HexColor as colour
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
EX=PROJECT/"extras/tier1"
DATA=EX/"evidence"
W,H=A4
M=72.5
WIDTH=W-2*M
INK="#0b263e"
ACCENT="#066862"
WARM="#a83e16"
GRAY="#435869"
PALE="#edf4f6"
RULE="#adc6cf"


def fmt(x, places=2, signed=False):
    if x is None:
        return "—"
    return (f"{x:+.{places}f}" if signed else f"{x:.{places}f}").replace("-", "−")


def rows(study):
    with study.open() as fh:
        return list(csv.DictReader(fh))


def stats():
    raw=json.loads((DATA/"tables/results.json").read_bytes())
    bill=json.loads((DATA/"accounting/bill.json").read_bytes())
    def y(g,a,t,m="metres"):
        return raw[g+"-running"]["levels"][a][t]["all"][m]
    result={}
    for g in ["cat","biped"]:
        f=lambda a,t,m="metres":y(g,a,t,m)
        for a in ["T1","T5","T6"]:
            result[f"{g}_{a}"]=" | ".join([fmt(f(a,t)) for t in ("earth","altered","dynamic","nine")]+
                [fmt(100*f(a,"dynamic","survive"),1)+"%"])
            result[f"{g}_{a}_next"]=" | ".join([fmt(f(a,"dynamic",m),3 if g=="biped" and m=="recovery" else 2) for m in ("response","recovery","inverted","credited")])
        for t in ("dynamic","fixed","specificity"):
            effect = raw[g+"-running"]["effects"]["T6-T5/"+t]
            lo,hi=effect["interval95"]
            result[g+t]=f'{fmt(effect["effect"],signed=True)} m [{fmt(lo,signed=True)}, {fmt(hi,signed=True)}]'
            result[g+t+"pairs"]=", ".join(fmt(v,signed=True) for v in effect["seeds"])
    result["fits"]=str(bill["motor"]["fits"])
    result["updates"]=f'{bill["motor"]["optimizer"]:,}'
    result["motor"]=f'{bill["motor"]["charged_decisions"]:,}'
    result["selectors"]=f'{bill["opponent"]["charged_decisions"]:,}'
    result["hours"]=fmt(bill["motor"]["fit_s"]/3600,2)
    result["cases"]=f'{bill["exam"]["cases"]:,}'
    result["exam"]=f'{bill["exam"]["commands"]:,}'
    result["judging"]=fmt(bill["exam"]["simulation_s"]/3600)
    assert bill["motor"]["charged_decisions"]==118413888
    assert raw["biped-running"]["eligible"]==[]
    assert all(v==1 for v in raw["holm"].values())
    return result


def para(txt, *, size=12, bold=False, tint=INK, lead=18):
    style=ParagraphStyle("p",fontName="ArialBold" if bold else "Arial",
                         fontSize=size,leading=lead,textColor=colour(tint),alignment=TA_LEFT,
                         spaceBefore=0,spaceAfter=0,splitLongWords=False)
    txt=html.escape(txt.strip(),quote=False)
    txt=re.sub(r"\*\*(.+?)\*\*",r"<b>\1</b>",txt)
    txt=re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)",r'<a color="#066862" href="\2">\1</a>',txt)
    return Paragraph(txt,style)


def sheet(chunks):
    widths=[int(k) for k in chunks[0].split()[1:]]
    assert sum(widths)==100
    cells=[s.split("|") for s in chunks[1:]]
    assert all(len(r)==len(widths) for r in cells), chunks
    values=[[para(x,bold=not i,tint="#ffffff" if i==0 else INK) for x in r] for i,r in enumerate(cells)]
    table=Table(values,colWidths=[v*WIDTH/100 for v in widths])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colour(INK)),
                          ("ROWBACKGROUNDS",(0,1),(-1,-1),[colour(PALE),colour("#ffffff")]),
                          ("LINEBELOW",(0,-1),(-1,-1),.5,colour(RULE)),
                          ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                          ("TOPPADDING",(0,0),(-1,-1),2.25),("BOTTOMPADDING",(0,0),(-1,-1),2.25),
                          ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5)]))
    return table


def photo(c, marker, y):
    _,tag,t=marker.split()
    source=(EX/"films"/(tag+".mp4")) if tag!="atlas" else PROJECT/"finals/stadium/video/loophole.mp4"
    buf=subprocess.check_output(["ffmpeg","-v","error","-threads","1","-ss",t,"-i",source,"-frames:v","1",
                                 "-threads","1","-f","image2pipe","-vcodec","png","pipe:1"])
    h=WIDTH*9/16
    c.drawImage(ImageReader(BytesIO(buf)),M,y-h,width=WIDTH,height=h)
    return h+9


def draw(c, num, p, total):
    label, heading, *content=p.strip().splitlines()
    c.bookmarkPage("p"+str(num))
    c.addOutlineEntry(heading, "p"+str(num))
    c.setFont("ArialBold",12)
    c.setFillColor(colour(ACCENT))
    y=H-M-12
    c.drawString(M,y,"THE IMPOSSIBLE OLYMPICS")
    c.setFont("Arial",12)
    c.drawRightString(W-M,y,label)
    c.setStrokeColor(colour(ACCENT))
    c.setLineWidth(1.6)
    c.line(M,y-9,W-M,y-9)
    y-=22
    items=re.split(r"\n\s*\n","\n".join(content).strip())
    for j,txt in enumerate([heading]+items):
        if j==0:
            body=para(txt,size=21,lead=25,bold=True)
        elif txt.startswith("# "):
            body=para(txt[2:],bold=True,tint=ACCENT)
        elif txt.startswith("@table"):
            body=sheet(txt.splitlines())
        elif txt.startswith("@photo"):
            y-=photo(c,txt,y)
            continue
        elif txt.startswith("@call"):
            body=para(txt[6:],tint=WARM,bold=True)
        else:
            body=para(txt)
        _,height=body.wrap(WIDTH,H)
        y-=height
        body.drawOn(c,M,y)
        y-=6 if txt.startswith("# ") else 8
    c.setStrokeColor(colour(RULE))
    c.setLineWidth(.5)
    c.line(M,M+20,W-M,M+20)
    c.setFillColor(colour(GRAY))
    c.setFont("Arial",12)
    c.drawString(M,M+3,"University of Haifa    /    Reinforcement Learning")
    c.drawRightString(W-M,M+3,f"{num}   /   {total}")
    c.showPage()
    return round(y-M-17,1)


def render(args):
    pdfmetrics.registerFont(TTFont("Arial",args.regular))
    pdfmetrics.registerFont(TTFont("ArialBold",args.bold))
    pdfmetrics.registerFontFamily("Arial",normal="Arial",bold="ArialBold")
    text=(HERE/"paper.txt").read_text()
    evidence=stats()
    text=re.sub(r"\{(\w+)\}",lambda m:evidence[m[1]],text)
    pages=text.strip().split("\n---\n")
    assert 8<=sum(not p.startswith("References") for p in pages)<=20
    stream=BytesIO()
    c=canvas.Canvas(stream,pagesize=A4,invariant=1,pageCompression=1,initialFontName="Arial",initialFontSize=12,initialLeading=18)
    c.setTitle("The Impossible Olympics | Robust reinforcement learning")
    c.setAuthor("The Olympians")
    gaps=[draw(c,i,p,len(pages)) for i,p in enumerate(pages,1)]
    c.save()
    print("Space above footer",gaps)
    if min(gaps)<0 and not args.proof:
        raise ValueError("Text overlaps footer")
    with args.output.open("xb") as f:
        f.write(stream.getvalue())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regular",required=True)
    p.add_argument("--bold",required=True)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--proof",action="store_true")
    render(p.parse_args())
