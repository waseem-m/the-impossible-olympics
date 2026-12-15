"""A4 Word layout, structured notes, editable equations, tables and inline figures."""
from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt, Mm, RGBColor
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as Vertical
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.part import XmlPart
from docx.opc.packuri import PackURI
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.text.paragraph import Paragraph

ROOT=Path(__file__).resolve().parents[1]
WIDTH=210/25.4-2
FONT='Arial'
HREF='125077'
INSIDE='http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
CONTENT='application/vnd.openxmlformats-officedocument.'


def e(tag,parent=None,value=None,**atts):
    el=OxmlElement(tag)
    for k,v in atts.items():
        el.set(qn(k.replace('__',':')) if '__' in k else k,str(v))
    if value is not None:
        el.text=str(value)
        if str(value)!=str(value).strip():
            el.set(qn('xml:space'),'preserve')
    if parent is not None:
        parent.append(el)
    return el


def typeface(st,n=12,color='000000',bold=False,italic=False,family=FONT):
    ft=st.font
    ft.name,ft.size,ft.bold,ft.italic=family,Pt(n),bold,italic
    ft.color.rgb=RGBColor.from_string(color)
    f=st.element.get_or_add_rPr().rFonts
    for key in list(f.attrib.keys()):
        if 'theme' in key.lower():
            del f.attrib[key]
    for name in ['eastAsia','cs','ascii','hAnsi']:
        f.set(qn('w:'+name),family)
    for t in ['w:color','w:sz','w:szCs','w:b','w:i']:
        for node in st.element.xpath('./w:rPr/'+t):
            for key in list(node.attrib.keys()):
                if 'theme' in key.lower():
                    del node.attrib[key]


def link(p,label,url):
    obj=e('w:hyperlink',r__id=p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=p.add_run(label)
    r.font.color.rgb=RGBColor.from_string(HREF)
    r.underline=True
    obj.append(r._r)
    p._p.append(obj)


def trace(p,text):
    """Asterisks mark emphasis. Brackets after _ introduce subscripts."""
    for i,part in enumerate(text.split('*')):
        for token in re.split(r'(_\{[^}]*\})',part):
            if not token:
                continue
            sub=token.startswith('_{')
            r=p.add_run(token[2:-1] if sub else token)
            if i%2:
                r.bold=True
            if sub:
                r.font.subscript=True


class Paper:
    def __init__(self):
        self.doc=d=Document()
        meta=d.core_properties
        meta.title='The Impossible Olympics'
        meta.subject='Do simulated runners benefit from practising changes in physics?'
        meta.author='The Impossible Olympics'
        meta.last_modified_by='The Impossible Olympics'
        meta.comments=''
        meta.keywords='reinforcement learning, locomotion, controlled experiments, PPO'
        s=d.sections[0]
        s.page_width=Mm(210)
        s.page_height=Mm(297)
        s.left_margin=s.top_margin=s.bottom_margin=s.right_margin=Inches(1)
        s.footer_distance=Inches(.44)
        s.header_distance=Inches(.42)
        for nm in ('Normal','Title','Heading 1','Heading 2','Caption','Footer','Footnote Text','Data cell','Data heading','Formula','Reference'):
            if nm not in d.styles:
                d.styles.add_style(nm,WD_STYLE_TYPE.PARAGRAPH)
            st=d.styles[nm]
            if nm!='Normal':
                st.base_style=d.styles['Normal']
            h=nm in ['Title','Heading 1','Heading 2']
            typeface(st,{'Title':19,'Heading 1':15,'Heading 2':13,'Footnote Text':12,'Footer':10}.get(nm,12),
                     'FFFFFF' if nm=='Data heading' else '243C50' if nm in ('Caption','Footer') else '000000',
                     h or nm=='Data heading')
            a=st.paragraph_format
            a.keep_together=h or nm.startswith('Data') or nm in ('Reference','Caption','Formula')
            a.keep_with_next=h
            a.line_spacing=1.5 if nm!='Footer' else 1.15
            a.widow_control=True
            a.space_before=Pt(6 if nm=='Heading 2' else 0)
            a.space_after=Pt({'Heading 1':8,'Heading 2':3,'Footer':0,'Data cell':0,'Data heading':0,
                              'Footnote Text':2,'Formula':4,'Reference':9,'Caption':8}.get(nm,6))
            if nm=='Reference':
                a.first_line_indent=Inches(-.22)
                a.left_indent=Inches(.22)
            for z in st.element.xpath('./w:pPr/w:pBdr|./w:rPr/w:spacing|./w:rPr/w:kern'):
                z.getparent().remove(z)
        st=d.styles.add_style('Footnote Reference',WD_STYLE_TYPE.CHARACTER) if 'Footnote Reference' not in d.styles else d.styles['Footnote Reference']
        typeface(st,12)
        st.font.superscript=True
        p=s.footer.paragraphs[0]
        p.style='Footer'
        p.alignment=Align.CENTER
        e('w:fldSimple',p._p,w__instr='PAGE')
        self.fns=e('w:footnotes')
        self.fn=XmlPart(PackURI('/word/footnotes.xml'), CONTENT+'wordprocessingml.footnotes+xml',self.fns,d.part.package)
        self.fn.get_style_id=d.part.get_style_id
        d.part.relate_to(self.fn,INSIDE+'footnotes')
        self.notes=[]
        for idx,tp in [(-1,'separator'),(0,'continuationSeparator')]:
            node=e('w:footnote',self.fns,w__id=idx,w__type=tp)
            r=e('w:r',e('w:p',node))
            e('w:'+tp,r)
        self.fig=self.tab=self.charts=0
        self.headings=[]

    def h(self,text,first=False):
        self.headings.append(text)
        a=self.doc.add_paragraph(text,'Title' if first else 'Heading 1')
        if not first:
            a.paragraph_format.page_break_before=True
        return a

    def sub(self,text):
        self.doc.add_paragraph(text,'Heading 2')

    def p(self,text='',source=None,style='Normal'):
        a=self.doc.add_paragraph(style=style)
        before=a._p.getprevious()
        if before is not None and before.tag==qn('w:tbl'):
            a.paragraph_format.space_before=Pt(7)
        trace(a,text)
        if source:
            self.note(a,source)
        return a

    def note(self,a,src):
        """One native Chicago footnote with one or more linked publications."""
        from bibliography import BOOKS
        self.notes.append(src)
        i=len(self.notes)
        e('w:footnoteReference',a.add_run(style='Footnote Reference')._r,w__id=i)
        note=e('w:footnote',self.fns,w__id=i)
        p=Paragraph(e('w:p',note),self.fn)
        p.style='Footnote Text'
        e('w:footnoteRef',p.add_run(style='Footnote Reference')._r)
        for key in src.split():
            author,title,location,url,short=BOOKS[key]
            p.add_run(' '+author+', “')
            link(p,title,url)
            p.add_run(',” '+location+'.')

    def equation(self,expr):
        """Subscripts via _{...}, superscripts via ^{...}. Keep as native Office Math."""
        p=self.doc.add_paragraph(style='Formula')
        p.alignment=Align.CENTER
        line=e('m:oMathPara',p._p)
        e('m:jc',e('m:oMathParaPr',line),m__val='center')
        o=e('m:oMath',line)

        def run(parent,text):
            if not text:
                return
            r=e('m:r',parent)
            e('m:sty',e('m:rPr',r),m__val='p')
            pr=e('w:rPr',r)
            e('w:rFonts',pr,w__ascii='Cambria Math',w__hAnsi='Cambria Math')
            e('w:sz',pr,w__val=24)
            e('m:t',r,text)
        begin=0
        for mt in re.finditer(r'([A-Za-zα-ωΑ-Ω0-9])([_^])\{([^}]+)\}',expr):
            run(o,expr[begin:mt.start()])
            sup=mt[2]=='^'
            s=e('m:sSup' if sup else 'm:sSub',o)
            run(e('m:e',s),mt[1])
            run(e('m:sup' if sup else 'm:sub',s),mt[3])
            begin=mt.end()
        run(o,expr[begin:])


    def table(self,title,head,rows,widths,right=None):
        self.tab+=1
        widths=[int(round(WIDTH*1440*w/sum(widths))) for w in widths]
        assert len(widths)==len(head)
        right=set(range(1,len(head))) if right is None else set(right)
        a=self.p('*Table '+str(self.tab)+'.* '+title,style='Caption')
        a.paragraph_format.keep_with_next=True
        a.paragraph_format.space_after=Pt(3)
        t=self.doc.add_table(rows=len(rows)+1,cols=len(head))
        t.autofit=False
        pr=t._tbl.tblPr
        tw=pr.find(qn('w:tblW'))
        tw.set(qn('w:type'),'dxa')
        tw.set(qn('w:w'),str(sum(widths)))
        borders=e('w:tblBorders')
        for side in ['top','left','bottom','right','insideH','insideV']:
            e('w:'+side,borders,w__val='single',w__sz='5',w__color='D9D9D9')
        pr.insert_element_before(borders,'w:tblLayout','w:tblLook')
        pad=e('w:tblCellMar')
        for side in ['top','bottom','left','right']:
            e('w:'+side,pad,w__w='24' if side in ('top','bottom') else '88',w__type='dxa')
        pr.insert_element_before(pad,'w:tblLook')
        e('w:tblCaption',pr,w__val=title)
        for c,w in zip(t.columns,widths):
            c.width=Pt(w/20)
        for i,row in enumerate([head]+list(rows)):
            assert len(row)==len(head),row
            tr=t.rows[i]._tr.get_or_add_trPr()
            e('w:cantSplit',tr)
            if not i:
                e('w:tblHeader',tr)
            for j,(cell,w,txt) in enumerate(zip(t.rows[i].cells,widths,row)):
                cell.width=Pt(w/20)
                e('w:shd',cell._tc.get_or_add_tcPr(),w__val='clear',w__fill='254767' if not i else 'F1F5F8' if i%2==0 else 'FFFFFF')
                cell.vertical_alignment=Vertical.CENTER
                a=cell.paragraphs[0]
                a.style='Data cell' if i else 'Data heading'
                a.alignment=Align.RIGHT if j in right else Align.LEFT
                a.paragraph_format.keep_with_next=not bool(i)
                a.paragraph_format.space_after=Pt(0)
                trace(a,str(txt))
        return t

    def figcap(self,title):
        self.fig+=1
        self.p('*Figure '+str(self.fig)+'.* '+title,style='Caption')

    def image(self,file,title,alt,size=WIDTH):
        p=self.doc.add_paragraph()
        p.alignment=Align.CENTER
        p.paragraph_format.line_spacing=1
        p.paragraph_format.space_after=Pt(3)
        p.paragraph_format.keep_with_next=True
        a=p.add_run().add_picture(str(ROOT/file),width=Inches(size))
        a._inline.docPr.set('descr',alt)
        self.figcap(title)

    def chart(self,title,alt,data,colors,height=2.48,axes=None):
        from wordchart import plot
        self.charts+=1
        plot(self,self.charts,alt,data,colors,height,axes)
        self.figcap(title)

    def references(self,order):
        from bibliography import BOOKS
        for group,keys in order:
            self.h(group)
            for k in keys.split():
                author,title,location,url,short=BOOKS[k]
                p=self.doc.add_paragraph(style='Reference')
                p.add_run(short+'. “')
                link(p,title,url)
                p.add_run('.” '+location.replace('1–8','pp.\u00a01–8')+'.')
        assert set(' '.join(self.notes).split())==set(' '.join(k for _,k in order).split())

    def save(self,dst):
        dst.parent.mkdir(exist_ok=True,parents=True)
        self.doc.save(dst)
        (dst.parent/'sections.txt').write_text('\n'.join(self.headings)+'\n')
        print(dst,len(self.headings),'sections,',len(self.notes),'notes,',self.tab,'tables,',self.fig,'figures')

