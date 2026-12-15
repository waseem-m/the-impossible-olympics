from report import *
w=Paper()
opening(w,False)
if 'middle' in globals():
    middle(w,False)
if 'later' in globals():
    later(w,False)
if 'last' in globals():
    last(w,False)
used=set(' '.join(w.notes).split())
w.references([(title,' '.join(k for k in keys.split() if k in used)) for title,keys in ORDER])
w.save(ROOT/'generated/proof/Draft.docx')

