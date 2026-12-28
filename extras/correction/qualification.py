"""Keep original comparisons and separate permission to make individual claims."""
from functools import partial
from . import contracts as c
from .provenance import check
from finish_line import data

EXPECTED={'Geometry':'Wide','Grad':'Wide','Noise':'Wide','KL41':'Living','KL42':'Living',
          'KL43':'Living','Control41':'Living','Control43':'Living'}
def archive_roles(records):
    by_id={}
    for i in ('Wide','Living','Geometry'):
        key=data.identity(records[i])
        if key in by_id:raise ValueError('ambiguous archive ancestry')
        by_id[key]=i
    roles={}
    for i,r in records.items():
        if r.get('experiment') or i in ('Fast','Living2','Mix1','Mix2','Mix3'):continue
        if r.get('parent'):
            role=by_id.get(data.identity(r['parent']))
            if role is None:raise ValueError('missing archive parent '+i)
            roles[i]=role
    for i,v in EXPECTED.items():check(roles.get(i),v,'original ancestry '+i)
    return roles

def bind(i,r,role,old,corrected):
    check(data.identity(old[i]['parent']),data.identity(old[role]),i+' source parent')
    check(data.identity(r['parent']),data.identity(corrected),i+' reconstructed parent')
    return dict(r,registered_parent=role,ancestry=dict(role=role,original=old[role]['checksum'],
                corrected=corrected['checksum'],identity=data.identity(corrected)))

def families(records,table):
    answer={}
    for tag in ('academy','clinic:'):
        pool=sorted(i for i,r in records.items() if not r.get('experiment') and r['view'].startswith(tag))
        if pool:
            item=c.pick(pool,'Living',partial(c.final_quality,table))
            item['deployment']=item['registered'] if item['eligible'] else None
            answer[tag]=item
    return answer

def authorize(claims,seal):
    """Suppress decisions only. All methods, paired observations and tests remain visible."""
    if 'allowed' not in seal:return  # unmodified historical evidence
    allowed=set(seal['allowed'])
    for i,result in claims.items():
        result['eligible']=i in allowed
        if i not in allowed:
            result['descriptive_only']=True
            for key in ('overall','champion','parent_gain'):
                if key in result:result[key]=False if key!='parent_gain' else None
            for key in ('adjusted_wins','supported_wins','beats_control'):
                if key in result:result[key]=[]
            if 'strict_dominance' in result:result['strict_dominance']={n:[] for n in (1,2)}
            for q in result.get('frontier',{}).values():q['strict_supported']=[]

def equivalent_bonuses(ids,lookup):
    """A speed bonus is inactive until the first legal finish.

    Only merge *inference* when a named alternative and its standard-bonus
    counterpart share the exact parent, seed, age, full interface and weights.
    Keep every validation choice, checkpoint, arm and trajectory.
    """
    from .inventory import valid_source
    aliases={}
    groups={}
    for i in sorted(ids):
        for value in ('0.1','0.25','0.5'):
            if not i.startswith('Fast-B-speed'+value+'-'):continue
            suffix=i.split('speed'+value+'-',1)[1]
            x=lookup(i)
            group=(suffix,data.identity(x))
            j=groups.setdefault(group,i)
            if i==j:continue
            y=lookup(j)
            for r in (x,y):valid_source(r)
            for col in ('age','seed','base_id','arm'):
                check(x[col],y[col],'identical role '+col)
            check(data.identity(x['parent']),data.identity(y['parent']),'duplicate parent')
            aliases[i]=j
    return aliases

def canonical(fields,aliases):
    for k in ('primary','qualified_primary'):
        fields[k]=aliases.get(fields[k],fields[k])
    fields['aliases']=aliases
    fields['allowed']=sorted({aliases.get(i,i) for i in fields['allowed']})
