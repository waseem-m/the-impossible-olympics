"""Self-contained native XY charts. The cache and the embedded sheet share the exact observations."""
from io import BytesIO
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font
from openpyxl.utils import get_column_letter
from docx.opc.part import Part
from docx.oxml.ns import nsmap
from layout import e,WIDTH,Inches,Pt,XmlPart,CONTENT,INSIDE,PackURI,Align


def data_book(data):
    wb=Workbook()
    ws=wb.active
    ws.title='Results'
    for row in data:
        ws.append(row)
    for header in ws[1]:
        header.font=Font(name='Arial',size=12,b=True,color='FFFFFF')
        header.fill=PatternFill('solid',fgColor='254767')
        ws.column_dimensions[header.column_letter].width=max(len(header.value)+8,19)
    for group in list(ws.rows)[1:]:
        for col,item in enumerate(group):
            item.font=Font(name='Arial',size=12)
            if col:
                item.number_format='0.0000'
    ws.freeze_panes='B2'
    ws.auto_filter.ref=ws.dimensions
    wb.properties.creator='The Impossible Olympics'
    buff=BytesIO()
    wb.save(buff)
    return buff.getvalue()


def c(parent,key,value=None):
    return e('c:'+key,parent,**({'val':str(value)} if value is not None else {}))


def fill(parent,ink):
    e('a:srgbClr',e('a:solidFill',parent),val=ink)


def line(parent,color,width=1):
    ln=e('a:ln',parent,w=int(width*12700))
    if color:
        fill(ln,color)
    else:
        e('a:noFill',ln)


def chart_font(parent,size=11):
    aux=c(parent,'txPr')
    e('a:bodyPr',aux)
    e('a:lstStyle',aux)
    p=e('a:p',aux)
    font=e('a:defRPr',e('a:pPr',p),sz=round(100*size))
    fill(font,'21364A')
    e('a:latin',font,typeface='Arial')
    e('a:endParaRPr',p,lang='en-US')


def series_ref(parent,field,j,values):
    isnum=field!='tx'
    kind='num' if isnum else 'str'
    ref=c(c(parent,field),kind+'Ref')
    col='$'+get_column_letter(j+1)+'$'
    addr=col+'2:'+col+str(len(values)+1) if isnum else col+'1'
    e('c:f',ref,"'Results'!"+addr)
    cache=c(ref,kind+'Cache')
    if isnum:
        e('c:formatCode',cache,'General')
    c(cache,'ptCount',len(values))
    for k,v in enumerate(values):
        e('c:v',e('c:pt',cache,idx=k),format(v,'.16g') if isnum else v)


def plot(out,num,alt,data,colors,height,axes):
    assert len(colors)==len(data[0])-1 and all(len(row)==len(data[0]) for row in data)
    assert [row[0] for row in data[1:]]==sorted(set(row[0] for row in data[1:]))
    root=e('c:chartSpace')
    pkg=out.doc.part.package
    part=XmlPart(PackURI('/word/charts/chart%d.xml'%num),CONTENT+'drawingml.chart+xml',root,pkg)
    book=Part(PackURI('/word/embeddings/Series%d.xlsx'%num),CONTENT+'spreadsheetml.sheet',data_book(data),pkg)
    c(root,'date1904',0)
    c(root,'lang','en-US')
    c(root,'roundedCorners',0)
    chart=c(root,'chart')
    c(chart,'autoTitleDeleted',1)
    area=c(chart,'plotArea')
    c(area,'layout')
    scatter=c(area,'scatterChart')
    c(scatter,'scatterStyle','lineMarker')
    c(scatter,'varyColors',0)
    for j,color in enumerate(colors,1):
        ser=c(scatter,'ser')
        c(ser,'idx',j-1)
        c(ser,'order',j-1)
        series_ref(ser,'tx',j,[data[0][j]])
        line(c(ser,'spPr'),color,1.95)
        symbol=c(ser,'marker')
        c(symbol,'symbol',('circle','square','diamond','triangle')[j-1])
        c(symbol,'size',5)
        sp=c(symbol,'spPr')
        fill(sp,color)
        line(sp,color,.9)
        for field,idx in [('xVal',0),('yVal',j)]:
            series_ref(ser,field,idx,[r[idx] for r in data[1:]])
        c(ser,'smooth',0)
    c(scatter,'axId',100)
    c(scatter,'axId',101)
    for j,(mn,mx,step) in enumerate(axes):
        ax=c(area,'valAx')
        c(ax,'axId',100+j)
        scale=c(ax,'scaling')
        c(scale,'orientation','minMax')
        c(scale,'max',mx)
        c(scale,'min',mn)
        c(ax,'delete',0)
        c(ax,'axPos','l' if j else 'b')
        if j:
            line(c(c(ax,'majorGridlines'),'spPr'),'D4DFE7',.6)
        e('c:numFmt',ax,formatCode='0',sourceLinked='0')
        c(ax,'majorTickMark','none')
        c(ax,'minorTickMark','none')
        c(ax,'tickLblPos','low')
        line(c(ax,'spPr'),'A6BECD',.75)
        chart_font(ax)
        c(ax,'crossAx',101-j)
        c(ax,'crosses','autoZero')
        c(ax,'crossBetween','midCat')
        c(ax,'majorUnit',step)
    line(c(area,'spPr'),None)
    legend=c(chart,'legend')
    c(legend,'legendPos','b')
    c(legend,'layout')
    c(legend,'overlay',0)
    chart_font(legend,11)
    c(chart,'plotVisOnly',1)
    c(chart,'dispBlanksAs','gap')
    line(c(root,'spPr'),None)
    chart_font(root)
    c(e('c:externalData',root,r__id=part.relate_to(book,INSIDE+'package')),'autoUpdate',0)
    p=out.doc.add_paragraph()
    p.alignment=Align.CENTER
    p.paragraph_format.line_spacing=1
    p.paragraph_format.space_after=Pt(2)
    p.paragraph_format.keep_with_next=True
    slot=e('wp:inline',e('w:drawing',p.add_run()._r),distT=0,distB=0,distR=0,distL=0)
    e('wp:extent',slot,cx=Inches(WIDTH-.03),cy=Inches(height))
    e('wp:docPr',slot,id=100+num,name='Plot %d'%num,descr=alt)
    e('a:graphicFrameLocks',e('wp:cNvGraphicFramePr',slot),noChangeAspect=1)
    data=e('a:graphicData',e('a:graphic',slot),uri=nsmap['c'])
    e('c:chart',data,r__id=out.doc.part.relate_to(part,INSIDE+'chart'))

