"""Registration, lineage and admission. Pure decision paths shared by simulation tests and the dispatcher."""
from functools import partial
from itertools import product
from .provenance import check,digest
SEEDS=(209101,209102,209103)
BASE=1572864
START=8*BASE
END=2*START
FIRST=(BASE//4,BASE//2,3*BASE//4,BASE,2*BASE,4*BASE,START)
ADDED=tuple(range(START+BASE,END+1,BASE))
GRID=FIRST+ADDED
ARMS={'Fast':'B','Living2':'C','Mix2':'C'}
RUNS=tuple((p,w,s) for p,w,s in product(ARMS,(64,128,256),SEEDS) if p=='Mix2' or w!=256)
NEW=tuple(product(('Fast','Living2'),(256,),SEEDS))
STUDIES=('Final','I','II','III')
MIX_B='Mix2-B-speed0.1-gae0.995-kl0-209103-12582912'
PRIMARY={'Final':'validation challenger vs Living','I':'Mix2-128-fixed','II':'width-by-duration',
         'III':['Fast-256-v128-fixed','Living2-256-v128-fixed']}
SHARED=tuple(f'{p}-{a}-speed0.1-gae0.995-kl0' for p,a in ARMS.items())
ORIGINAL=tuple(f'{p}-{a}-speed{bonus}-gae0.995-kl0' for p in ARMS for a in 'BC'
               for bonus in (('0.1','0.25','0.5') if p=='Fast' and a=='B' else ('0.1',)))
REFS={'Fast':('k0.000000-lr0.50',208041,START,'fecce6e2530b7e189922590ba159a5727e72e6eb7257d977a44816602bff05b9',
             'ffbca9f3546bbfd7406e8b7468bfd1e81f4890486a12fe60a72ee4d0ff3baaea'),
      'Living2':('k0.000000-lr1.00',208042,4*BASE,'cdf1a9ef97e5120ab2dcc44566e5f748b7e14b7c76739d752d352d3fcb37a37e',
                 '798f6dba4939acbdbeb470e7a79d24e5a07a9614b8a66ec90860d0d465149ead')}
LIVING='f994b79c8f4be19669694d3aecb84263b11cb52d4de6f17288e285fddc7956d2'
SPRING='259953799288d071003443c492b8a3e014895904f965f0588273a4073c047d97'

def race_keys(study,block):
    # Paired at both distances. Second module uses an offset of 15,000,000.
    if study not in STUDIES or block not in range(3):raise ValueError('unregistered test')
    first=2132000000+10000*STUDIES.index(study)+1000*block
    return list(range(first,first+176))

def cases(study,stage,n):
    from finish_line import data
    if stage in ('dev','validation'):return data.panel(stage,n)
    if stage not in ('fresh0','fresh1','fresh2'):raise ValueError('unsealed panel')
    return [dict(row,key=k) for row,k in zip(data.panel('validation',n),race_keys(study,int(stage[-1])),strict=True)]

def crit(p,w,s):
    return (f'{p}-{ARMS[p]}-speed0.1-gae0.995-kl0' if w==64 else f'{p}-w{w}',s)

def label(p,w,s,a):
    name,_=crit(p,w,s)
    return f'{name}-{s}-{a}'

def branch(study,extend=()):
    """Each deep increment has exactly one owner. A positive I decision uses its own release."""
    extend=tuple(extend)
    if extend and extend not in {(p,w) for p,w,s in RUNS if w>64}:raise ValueError('invalid extension')
    owned=[r for r in RUNS if extend and r[0]==extend[0] and r[1] in (64,extend[1])]
    if study=='Final':return [(g,s,FIRST) for g in ORIGINAL for s in SEEDS]
    if study=='I':return [(*crit(*r),FIRST) for r in RUNS if r[1]>64]
    if study=='I-depth':return [(*crit(*r),ADDED) for r in owned]
    if study=='II':return [(*crit(*r),ADDED) for r in RUNS if r not in owned]
    if study=='III':return [(*crit(*r),GRID) for r in NEW]
    raise ValueError(study)

def jobs(study,extend=()):
    prev={'Final':'parents','I':'complete/Final','I-depth':'decide/I',
          'II':'complete/I','III':'complete/II'}[study]
    for career,s,grid in branch(study,extend):
        for a in grid:
            earlier=GRID[GRID.index(a)-1] if a!=FIRST[0] else None
            deps=[prev]+([f'fit/{career}/{s}/{earlier}'] if earlier else [])
            yield f'fit/{career}/{s}/{a}',deps,dict(career=career,seed=s,age=a,owner=study)

def validate_shape(prior,seal,proof):
    # Test structural completeness, never a particular old winner or a roster length.
    check(proof['study'],prior,'predecessor')
    check(proof['seal'],digest(seal),'predecessor seal')
    ids=set(seal['records'])
    check(ids,set(seal['identities']),'roster identities')
    if not ids or any(k not in ids for k in seal.get('references',())):raise ValueError('missing baseline')
    expected={f'{i}/{n}/{b}' for i in ids for n in (1,2) for b in range(3)}
    check(set(proof['receipts']),expected,'exact confirmation coverage')
    if not all(proof['receipts'].values()):raise ValueError('missing proof')
    check(seal['keys'],[race_keys(prior,b) for b in range(3)],'registered keys')
    return sorted(ids)

def validate_previous(prior,seal,proof):
    from .evidence import verify_predecessor
    validate_shape(prior,seal,proof)
    return verify_predecessor(prior,seal,proof)

def pick(ids,parent,grade,incumbent=None):
    """Keep the original max including failure ties. Fallback uses no other seed."""
    q={i:grade(i) for i in ids}
    if not q:raise ValueError('missing career')
    registered=max(q,key=q.get)
    ok=bool(q[registered][0])
    fallback=parent
    if incumbent is not None:
        if incumbent not in q:raise ValueError('incumbent outside this seed, arm or scope')
        if q[incumbent][0]:fallback=incumbent
    return dict(registered=registered,eligible=ok,qualified=registered if ok else fallback,
                passed=[k for k in ids if q[k][0]],candidates=len(ids),fallback=None if ok else fallback)

def final_quality(table,i):
    from finish_line.selection import balance,point
    ref=table['Living'];a=table[i]
    return (all(point(a[n])[0]>=point(ref[n])[0]-.05 and point(a[n])[1]>=.97*point(ref[n])[1]
            and a[n]['nominal']['rate']>=ref[n]['nominal']['rate']-.05 for n in (1,2)),balance(a))

def width_selection(study,table,out,extend=(),quality=None):
    from critic_study.route import quality as original
    quality=quality or partial(original,out,table)
    grid=FIRST if study=='I' else GRID
    selection={}; methods={};nominees={};deployment={}
    runs=RUNS+(NEW if study=='III' else ())
    for p,w,s in runs:
        options=[label(p,w,s,a) for a in grid]
        selection[f'{p}-{w}-{s}']=pick(options,p,partial(quality,p))
    for p in ARMS:
        widths=sorted({w for name,w,s in runs if name==p})
        for w in widths:
            choices=[selection[f'{p}-{w}-{s}']['registered'] for s in SEEDS]
            nominees[f'{p}-{w}']=max(choices,key=partial(quality,p))
            passed=[i for i in choices if quality(p,i)[0]]
            deployment[f'{p}-{w}']=max(passed,key=partial(quality,p)) if passed else None
            for ref in (widths if study=='III' else [64]):
                if ref>=w:continue
                ages={'fixed':START if study=='I' else END,'selected':None}
                if study!='I':ages['start']=START
                elif list(extend)==[p,w]:ages['deep']=END
                for mode,age in ages.items():
                    key=f'{p}-{w}-'+(f'v{ref}-' if study=='III' else '')+mode
                    for rule in (['registered','qualified'] if not age else ['registered']):
                        def get(v,s):
                            return label(p,v,s,age) if age else selection[f'{p}-{v}-{s}'][rule]
                        methods[key+('-eligible' if rule=='qualified' else '')]=[
                            dict(parent=p,seed=s,treatment=get(w,s),control=get(ref,s)) for s in SEEDS]
    return dict(choices=selection,methods=methods,nominees=nominees,deployment=deployment)
