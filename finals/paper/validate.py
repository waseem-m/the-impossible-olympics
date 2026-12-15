"""Verify the editable report against its data sources and the final rendered pages."""
from io import BytesIO
from zipfile import ZipFile
import argparse
import csv
import math
import posixpath
import re
import subprocess
import unicodedata
from lxml import etree as ET
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries
from pypdf import PdfReader
from layout import ROOT
from bibliography import BOOKS

PROOF=ROOT/'generated/proof'
WORD='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
CHART='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
FIELDS={
    1:('algorithm_summary','method',{'REINFORCE':'MC','With baseline':'Baseline','One-step TD':'TD','PPO':'PPO'}),
    2:('validation_curve','camp',{'Blitz':'Blitz','Atlas':'Atlas','Jolt':'Jolt'}),
}


def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1.e-9,rel_tol=1.e-10),(a,b)


def verify_plot(archive,number):
    chart=ET.fromstring(archive.read(f'word/charts/chart{number}.xml'))
    sheet=load_workbook(BytesIO(archive.read(f'word/embeddings/Series{number}.xlsx')),data_only=True)['Results']
    n=0
    for k in ('str','num'):
        for item in chart.findall('.//'+CHART+k+'Ref'):
            name,ref=item.findtext(CHART+'f').split('!')
            assert name.strip("'")==sheet.title
            c0,r0,c1,r1=range_boundaries(ref)
            assert c0==c1
            part=item.find(CHART+k+'Cache')
            points=part.findall(CHART+'pt')
            assert len(points)==int(part.find(CHART+'ptCount').get('val'))==r1-r0+1
            for i,p in enumerate(points):
                assert int(p.get('idx'))==i
                value=p.findtext(CHART+'v')
                original=sheet.cell(i+r0,c0).value
                if k=='str':
                    assert value==original
                else:
                    close(value,original)
                n+=1
    table,key,legend=FIELDS[number]
    with (ROOT/'generated/tables'/(table+'.csv')).open() as f:
        source=list(csv.DictReader(f))
    data={(int(r['round']),r[key]):float(r['score']) for r in source}
    assert len(data)==len(source)==(sheet.max_row-1)*(sheet.max_column-1)
    assert sorted(legend)==sorted(z.value for z in sheet[1][1:])
    assert sorted({x for x,y in data})==[z.value for z in sheet['A'][1:]]
    for i in range(2,sheet.max_row+1):
        for j in range(2,sheet.max_column+1):
            close(data[sheet.cell(i,1).value,legend[sheet.cell(1,j).value]],sheet.cell(i,j).value)
    print('Chart',number,'checked',n,'cached values and',len(data),'CSV scores.')


def inspect_docx(file):
    with ZipFile(file) as doc:
        assert doc.testzip() is None
        links=set()
        for s in doc.namelist():
            if not s.endswith('.rels'):
                continue
            base=posixpath.dirname(posixpath.dirname(s))
            for element in ET.fromstring(doc.read(s)):
                ref=element.get('Target')
                if element.get('TargetMode')=='External':
                    assert ref.startswith(('https://','http://'))
                    links.add(ref)
                else:
                    assert posixpath.normpath(posixpath.join(base,ref)).lstrip('/') in doc.namelist(),ref
        assert links=={item[3] for item in BOOKS.values()},links
        root=ET.fromstring(doc.read('word/document.xml'))
        refs=[x.get(WORD+'id') for x in root.findall('.//'+WORD+'footnoteReference')]
        notes=ET.fromstring(doc.read('word/footnotes.xml'))
        bodies=[q.get(WORD+'id') for q in notes if int(q.get(WORD+'id'))>0]
        assert refs==bodies and len(set(refs))==len(refs)>0
        props=root.find('.//'+WORD+'pgMar')
        assert all(props.get(WORD+s)=='1440' for s in ('top','left','bottom','right'))
        styles=ET.fromstring(doc.read('word/styles.xml'))
        for name in ['Normal','Data cell','Reference','Data heading','Caption','Formula','Footnote Text']:
            fmt=next(e for e in styles.findall(WORD+'style') if e.find(WORD+'name').get(WORD+'val','').lower()==name.lower())
            assert fmt.find(WORD+'rPr/'+WORD+'rFonts').get(WORD+'ascii')=='Arial',name
            assert fmt.find(WORD+'rPr/'+WORD+'sz').get(WORD+'val')=='24',name
            assert fmt.find(WORD+'pPr/'+WORD+'spacing').get(WORD+'line')=='360',name
        assert len(root.findall('.//{*}chart'))==len(FIELDS)
        assert len(root.findall('.//{*}oMath'))>=8
        assert all(n.get('descr') for n in root.findall('.//{*}docPr'))
        for number in FIELDS:
            verify_plot(doc,number)
        print('DOCX',len(refs),'notes,',len(links),'sources,',len(root.findall('.//{*}tbl')),'native tables,',
              len(root.findall('.//{*}oMath')),'native equations.')


def plain(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).lower() if c.isalnum())


def inspect_pdf(pdf):
    sections=(PROOF/'sections.txt').read_text().splitlines()
    pages=ET.fromstring(subprocess.check_output(['pdftotext','-bbox-layout',str(pdf),'-'])).findall('.//{*}page')
    assert len(pages)==len(sections)==22,(len(pages),len(sections))
    urls=set()
    reader=PdfReader(pdf)
    for i,(s,p,r) in enumerate(zip(sections,pages,reader.pages)):
        assert abs(float(p.get('width'))-595.28)<1. and abs(float(p.get('height'))-841.89)<1.
        lines=p.findall('.//{*}line')
        data=' '.join(w.text or '' for w in p.findall('.//{*}word'))
        assert plain(data).startswith(plain(s)),(s,data[:95])
        assert s.startswith('References')==(i>=20)
        assert not re.search(r'�|TODO|TBD|FIXME|#REF!|Error: Reference|DRAFT',data)
        for el in lines:
            assert 62<=float(el.get('xMin'))<=float(el.get('xMax'))<532,(s,ET.tostring(el)[:200])
            assert 67<=float(el.get('yMin'))<=float(el.get('yMax'))<822,(s,ET.tostring(el)[:200])
        for link in r.get('/Annots',[]):
            uri=link.get_object().get('/A',{}).get('/URI')
            if uri:
                urls.add(uri)
    assert len(urls)>=len(set(r[3] for r in BOOKS.values()))
    print('PDF',len(urls),'distinct web links. 20 content pages and 2 reference pages in order.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--draft',action='store_true')
    draft=p.parse_args().draft
    key='Draft' if draft else 'Impossible_Olympics'
    inspect_docx(PROOF/(key+'.docx'))
    inspect_pdf(PROOF/('complete' if draft else 'main')/(key+'.pdf'))
