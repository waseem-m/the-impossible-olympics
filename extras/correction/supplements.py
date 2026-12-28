"""Independent report jobs and event blocks share the same preemptible worker pool."""
from .ledger import Board
from .contracts import ORIGINAL,SEEDS,GRID,FIRST,ARMS,crit,RUNS,NEW,STUDIES
from .graph import age_id
from .inventory import OUT,read
from .provenance import check

def register(b):
    b.add('audit/historical','illustrate',17,{},['release-integration'])
    for p in ('Living',*ARMS):
        b.add('anchor/'+p,'catalogue',12,dict(anchor=p),['parents'])
    b.add('view/anchors','replay',17,dict(anchors=True),['anchor/'+p for p in ('Living',*ARMS)])
    for v in ('v1','v2'):
        b.add('events/'+v,'event-start',37,dict(version=v),['earlier'])
    b.add('view/spacing','replay',20,{},['spacing/complete'])
    tasks=[]
    for stage in STUDIES:
        groups=[(name,FIRST) for name in ORIGINAL] if stage=='Final' else [
          (crit(p,w,s)[0],(GRID if stage=='III' else FIRST if stage=='I' else GRID[len(FIRST):]))
            for p,w,s in (NEW if stage=='III' else RUNS)
            if s==SEEDS[0] and (stage!='I' or w!=64)]
        for name,ages in groups:
            for age in ages:
                b.add(f'curve/{name}/{age}','report',23,dict(career=name,age=age,stage=stage),
                    ['view/anchors']+['measure/'+age_id(name,s,age) for s in SEEDS])
                tasks.append(f'curve/{name}/{age}')
        b.add('catalogue/'+stage,'catalogue',24,dict(stage=stage),['publication/'+stage,*tasks])
    b.add('review/package','report-end',28,{},['catalogue/'+st for st in STUDIES]+
          ['verified/earlier','verified/legacy-finals','audit/historical','view/spacing',
           'events/v1/independent','events/v2/independent']+
          [r[0] for r in b.db.execute("select id from task where kind='report'")])
if __name__=='__main__':
    b=Board()
    with b.transaction():register(b)
    check(b.db.execute("select count(*) from task where kind='report'").fetchone()[0],170,'complete triple reports')
