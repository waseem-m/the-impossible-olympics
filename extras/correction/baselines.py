"""Frozen historical challengers. No historical race packet can cross this boundary."""
from .contracts import MIX_B
from .inventory import PREVIOUS,read,valid_source
from .provenance import checksum,check

def comparators(stage,ids,info,put):
    from finish_line.data import identity
    src=PREVIOUS[stage];p=src/'confirmation-lock.json'
    if stage=='III' and not (src/'complete.json').is_file():
        raise RuntimeError('Historical matrix still in progress, defer its references until published')
    d=read(p);roster=d.get('records') or read(src/'shortlist.json')['records']
    roles=set(d.get('nominees',{}).values())
    if stage=='Final':roles.update(['Living','Fast','Living2','Mix2','Geometry','Wide',MIX_B,d['primary']])
    for group in read(src/'verdict.json')['frontier'].values():roles.update(group)
    # A physically identical controller is evaluated exactly once per matched panel.
    seen={identity(info(i)):i for i in sorted(ids)}
    added={}
    for i in sorted(roles):
        r=roster[i]
        valid_source(r)
        if i not in d['identities']:raise ValueError('historical athlete outside locked roster')
        key=identity(r)
        if key not in seen:
            label='historical-'+stage+'-'+i
            base={k:v for k,v in r.items() if k not in ('base_id','registered_parent','experiment')}
            base.update(original_campaign=stage,original_id=i,original_lock=checksum(p),comparison='B')
            put(label,base)
            seen[key]=label
        name=seen[key]
        check(identity(info(name)),key,'historical inference identity')
        added.setdefault(name,[]).append(i)
    return added
