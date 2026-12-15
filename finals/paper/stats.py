"""Check rendered page inventory and identify spills before visual proofing."""
import sys, subprocess, pathlib, xml.etree.ElementTree as ET
root=pathlib.Path(sys.argv[1])
pdf=next(root.glob('*.pdf'))
sections=(root.parent/'sections.txt').read_text().splitlines()
tree=ET.fromstring(subprocess.check_output(['pdftotext','-bbox-layout',str(pdf),'-']))
pages=tree.findall('.//{*}page')
for index,page in enumerate(pages):
    lines=page.findall('.//{*}line')
    units=[(' '.join(w.text for w in l),float(l.get('yMin')),float(l.get('yMax'))) for l in lines]
    body=[l for l in units if l[1]<785]
    text=' '.join(w[0] for w in body)
    width=[l for l in lines if float(l.get('xMin'))<65 or float(l.get('xMax'))>530]
    print('%2d'% (index+1),('%3d'%len(text.split())),('%.0f'%max((l[2] for l in body),default=0)).rjust(3),
          '  ' if index<len(sections) and text.startswith(sections[index][:15]) else '!!',
          text[:46], ('  width %d'%len(width) if width else ''))
print(len(sections),'sections,',len(pages),'pages')

