"""Check high-risk fixed-width text in rendered HTML. Run after tools/chapters.cjs.

The actual app measures content and fits it when fonts load or change. This
independent preflight uses the embedded font metrics, without launching a browser.
It does not emulate CSS layout or test playback.
"""
from pathlib import Path
from lxml import html
from PIL import ImageFont
from functools import lru_cache

ROOT=Path(__file__).resolve().parents[1]
LATO=ROOT/'stadium'/'fonts'
H=ROOT/'generated'/'chapters'
FAMILY={400:'Regular',700:'Bold',800:'Heavy',900:'Black',901:'BlackItalic'}


@lru_cache(None)
def face(weight):
    return ImageFont.truetype(str(LATO/('Lato-'+FAMILY[weight]+'.ttf')),500)


def extent(s,size,weight,track=0):
    return size*(face(weight).getlength(s)/500+track*len(s))


def check():
    tests=[]
    def limit(label,length,room):
        tests.append((ident,label,length,room))
    files=sorted(H.glob('*.html'))
    assert len(files)>=26
    for file in files:
        ident=file.stem
        data=html.parse(str(file))
        xp=data.xpath
        def text(tag):
            return tag.text_content().strip().replace('\n',' ')
        # fitPage moves the siblings before the action bar into a fitted container.
        assert len(xp('//section[contains(@class,"stage")]'))==1,ident
        assert not xp('//*[@class="actions" and not(parent::section)]'),ident
        for n in xp('//h1'):
            assert len(n)==2 and n[0].tag=='br'
            limit('top line',extent(n.text.strip().upper(),6.43,901,-.05),48)
            limit('bottom line',extent(text(n[1]).upper(),6.43*1.19,901,-.05),48)
        for n in xp('//h2'):
            hero=bool(xp('//div[@class="homecopy"]'))
            limit('title',extent(text(n),3.98 if hero else 4.05,900,-.026),48 if hero else 89.6)
        for n in xp('//div[@class="kicker"]'):
            hero=bool(xp('//div[@class="homecopy"]'))
            limit('caption',extent(text(n).upper(),1.22 if hero else 1.56,900,.11),48 if hero else 89.6)
        for n in xp('//p[@class="intro"]'):
            limit('lead',extent(text(n),2.12,400),89.6)
        for n in xp('//div[@class="actions"]'):
            parts=n.xpath('.//button[@class="launch"]')
            assert len(parts)==1
            w=extent(text(parts[0]),1.85,900)+4.56
            for brief in n.xpath('.//div[@class="answer"]'):
                limit('navigation',w+1.6+extent(text(brief),1.74,400),89.6)
        for n in xp('//div[@class="col"]/h3'):
            holder=n.getparent().getparent()
            big='big' in holder.get('class','')
            slot=34.52 if big and n.getparent().getprevious() is not None else (51.08 if big else 42.)
            limit('subheading',extent(text(n),2.55,900),slot)
        for n in xp('//svg'):
            _,_,w,h=map(float,n.attrib.get('viewBox',n.attrib.get('viewbox')).split())
            labels=[]
            for el in n.xpath('.//text'):
                sz=float(el.get('font-size'))
                weight=int(el.get('font-weight',400))
                x,y=float(el.get('x')),float(el.get('y'))
                t=text(el)
                width=extent(t,sz,weight)
                a=x-width*{'end':1,'start':0,'middle':.5}[el.get('text-anchor','start')]
                assert a>=0 and a+width<=w and y-sz>=0 and y+.25*sz<h,(ident,t,a,y,sz,w,h)
                for u,v,xx,yy,other in labels:
                    if a<xx and a+width>u and y-sz*.85<yy and y+.15*sz>v:
                        raise ValueError(f'Overlapping chart labels {t} {other}')
                labels.append((a,y-.85*sz,a+width,y+.15*sz,t))
    print('Examined',len(files),'static views and',len(tests),'text widths plus chart labels.')
    for i,item,w,room in sorted(tests,key=lambda r:r[3]-r[2])[:6]:
        print(i,item,round(w,2),'of',room)
    assert all(w<=room for _,_,w,room in tests),[x for x in tests if x[2]>x[3]]


if __name__=="__main__":
    check()

