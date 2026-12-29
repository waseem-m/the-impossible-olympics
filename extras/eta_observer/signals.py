"""Small, read-only identity checks. No capability or scientific content is read."""
from hashlib import sha256
import json
import re
from stat import S_ISREG

GATES = {f'G{i}' for i in range(1,11)}


def identity(path):
    """A replacement can reuse the inode or the original modification time."""
    try:
        st=path.lstat()
    except FileNotFoundError:
        return None,0
    if not S_ISREG(st.st_mode):
        raise ValueError('Invalid marker type')
    return ':'.join(map(str,(st.st_dev,st.st_ino,st.st_size,st.st_ctime_ns,st.st_mtime_ns))),st.st_mtime


def fingerprint(*values):
    return sha256(json.dumps(values,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def registration(doc):
    return bool(isinstance(doc,dict) and doc.get('branch') and
                re.fullmatch('[a-f0-9]{64}',str(doc.get('build',''))) and
                re.fullmatch('[a-f0-9]{40}',str(doc.get('head',''))))


def delivery(s, *, panel=False):
    """Visible guard predicates. Database permits remain exclusively producer-owned."""
    g=s['gates']
    if not 0<=s['now']-g['at']<600:
        return 'Guard timestamp stale or future'
    if g.get('failure') or g.get('disarmed') or g.get('pending'):
        return 'Guard failure, disarm or pending checks'
    if not g.get('science') or not g.get('delivery') or set(g.get('passed',()))!=GATES:
        return 'Missing science, delivery or G1–G10 evidence'
    if panel and (g.get('matrix_error') or not g.get('matrix')):
        return 'Historical matrix unavailable or revoked'
    if g.get('cost_error'):
        return 'Cost evidence error'
    if s.get('offline'):
        return 'Campaign hold'
    if not 0<=s['now']-s['snap']['at']<600:
        return 'Campaign timestamp stale or future'
    # status41 can advance independently. A contradictory same-build pair is
    # unresolved until the two publishers agree. Missing legacy fields stay absent.
    other=s['snap'].get('review',{})
    if other:
        keys=('science','delivery','matrix') if panel else ('science','delivery')
        if any(other.get(k)!=g.get(k) for k in keys):
            return 'Conflicting campaign and guard observations'
    if panel and s.get('local_mismatch'):
        return 'Local release identity mismatch'
    return None


def missing_release(reason):
    # Only the specific ENOENT from handover.release. No catch-all string match.
    return bool(re.fullmatch(
        r"""\[Errno 2\] No such file or directory: ['"](?:[^'"\n]*/)?release-authority\.json['"]""",
        str(reason)))


def allow_wait(s, permission):
    """Do not promote a transient missing-file report to a successful check."""
    p,g,now=s['after'],s['grant'],s['now']
    hb=p['panel']
    return bool(permission['state']=='pending' and not s.get('authority') and not p.get('veto')
        and not p.get('panel_gate_issue') and p.get('scored_at') and p.get('concurrent')
        and p.get('trial') and p.get('qualified') and not p.get('drain')
        and hb.get('mode')=='protected-only' and missing_release(hb.get('reason'))
        and hb.get('stage')=='full' and hb.get('retired') and hb.get('active')==0
        and not hb.get('generic') and hb.get('owner') and hb['owner'][0]==g.get('pid')
        and hb.get('epoch') and hb['epoch']==g.get('epoch')
        and all(0<=now-x.get('at',0)<15 for x in (hb,g))
        and not any(g.get(k) for k in ('corrected','generic','generic_budget','supplementary',
                                       'count','critic_requested','target','visual')))


def accepted(s, history, warnings, names):
    """Keep scheduler acceptance distinct from mutable receipt presence and clearance."""
    snap=s['snap']
    saved=s.setdefault('accepted',{})
    actual={}
    disputed=s['disputed']={}
    pending=s['pending']={}
    for key,name in names.items():
        if not key.startswith('complete/') and key!='review/package':
            continue
        stage=key.split('/')[1] if key.startswith('complete/') else 'all'
        mark=s['done'].get(key)
        if stage=='all':
            mark=s.get('package_receipt') or mark
        when=snap['expected'][stage]
        old=saved.get(key)
        # Earlier package rows dated a file, not the official scheduler finish.
        # Only migrate the old time if it agrees with the current official pair.
        if not old and key in s.get('receipt_ids',{}):
            for row in reversed(history):
                if row.get('issued_at',row['at'])>s['now']:
                    continue
                st=next((r for r in row['stages'] if r['name']==name),None)
                if st and st['state']=='complete' and st.get('actual')==when:
                    old=saved[key]=dict(at=when,marker=s['receipt_ids'][key])
                    break
        ident=s.get('receipt_ids',{}).get(key)
        pair=when==snap['slower'][stage] and 0<when<snap['at']<=s['now']
        agreed=bool(mark and mark<=when+1 and mark<=s['now'] and pair)
        if old and (not agreed or old['at']!=when or ident!=old['marker']):
            disputed[key]=old['at']
            warnings.append(name+' · accepted evidence changed or disappeared')
        elif agreed:
            actual[key]=when
            saved[key]=dict(at=when,marker=ident)
        elif mark:
            pending[key]=mark
            if mark>s['now']:
                warnings.append(name+' · future receipt timestamp')
    return actual
