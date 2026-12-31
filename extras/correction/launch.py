"""Manual, idempotent admission. An empty queue or old gate log never releases work."""
import subprocess,shutil,time
from .ledger import Board,atomic,keyfile,allowed
from .provenance import (LOCAL,OUT,EXTRAS,TRAIN_END,CLOSE,VERSION,semantics,sources,check,checksum,digest)
from .inventory import plans,read
from .contracts import STUDIES,PRIMARY,race_keys
from .graph import initial
from .release import suite

GATES=('check-slot-0','check-slot-1',*('release-'+x for x in ('physics','races','critics','defects','pilot','ancestry')))
def verify(b):
    evidence={}
    for gate in GATES:
        r=b.db.execute('SELECT * FROM task WHERE id=?',(gate,)).fetchone()
        if r is None or r['status']!='done':raise RuntimeError('Gate not passed: '+gate)
        f=keyfile(LOCAL/'receipts',gate,'.json')
        check(checksum(f),r['receipt'],'proof')
        obj=read(f)
        check(obj['token'],r['token'],'attempt')
        q=obj['result']
        if gate.startswith('release-'):
            check(q['semantics'],semantics(),'gate revision '+gate)
            if gate=='release-pilot':
                check(set(q['pairs']),{'64','128','256'},'matched pilot')
                check(len(set(digest(pair['rollout']) for pair in q['pairs'].values())),1,'initial parity')
            elif gate=='release-ancestry':
                check(q['motor'],'identical','rollout resume')
                check(len(q['paired']),4,'ancestry pilot')
            else:
                check(q['modules'],suite(gate[8:]),'suite completeness')
                for mod,sha in q['tests'].items():check(checksum(EXTRAS/(mod.replace('.','/')+'.py')),sha,'test change')
        evidence[gate]=dict(receipt=r['receipt'],result=q)
    return evidence

def manifest():
    p=OUT/'protocol.json'
    record=read(p)
    from .provenance import registration
    registration(record)
    check(checksum(OUT/'lineage.json'),record['lineage'],'training inputs')
    check(checksum(OUT/'gates.json'),record['gates'],'release gates')
    return read(OUT/'lineage.json')

def launch():
    if not __debug__:raise ValueError('assertions required')
    b=Board()
    f=OUT/'protocol.json'
    if f.is_file():
        book=manifest()
    else:
        evidence=verify(b)
        grant=read(LOCAL/'grant.json')
        if not grant['healthy'] or time.time()-grant['at']>120 or sum(grant[k] for k in
            ('critic_requested','generic','corrected','visual'))>21:raise ValueError('slot authority')
        if not allowed(shutil.disk_usage('/mnt/shared').free,shutil.disk_usage(LOCAL).free,
                       grant['usage']['projected'],8,(0,30<<30)):raise ValueError('insufficient headroom')
        if time.time()>=TRAIN_END:raise ValueError('late release')
        book=plans()
        atomic(OUT/'lineage.json',book)
        atomic(OUT/'gates.json',evidence)
        atomic(f,dict(version=VERSION,semantics=semantics(),sources=sources(),at=time.time(),
            revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            lineage=checksum(OUT/'lineage.json'),gates=checksum(OUT/'gates.json'),
            summary=book['summary'],train_end=TRAIN_END,close=CLOSE,primary=PRIMARY,
            confirmation={s:[race_keys(s,b) for b in range(3)] for s in STUDIES},
            evaluation='Only Final and I–III receive 3 x 176 at each distance. Native studies keep their registered panel sizes.',
            rule='Use original max and independently report same-seed qualified incumbent or parent. No score flows back from confirmation.'))
    with b.transaction():initial(b,book)
    print(read(f)['summary'],b.db.execute('SELECT count(*) FROM task').fetchone()[0],'tasks currently registered')
if __name__=='__main__':launch()
