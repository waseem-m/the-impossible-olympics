"""Read-only cross-check using only Python's standard library. No RL packages or retraining.

This does not call any project training or analysis routines. Replay verification at
simulation time is separate (crossed.py stores the hashes this program checks).
"""
import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence'
T=ROOT/'generated'/'tables'
CUTS=('initial','end_change','post','finish','recovery')
WORLDS=('Moon','Butter','Sleepy')
CAMPS={'B':'Blitz','A':'Atlas','J':'Jolt'}
if not __debug__:
    raise RuntimeError("Run without -O so assertions stay enabled.")


def read_json(p):
    return json.loads(p.read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf8',newline='') as fh:
        yield from csv.DictReader(fh)


def checksum(p):
    with p.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def close(x,y,tol=1.e-9):
    a,b=float(x),float(y)
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol,(a,b)


def index(iterator,*keys):
    db={}
    for r in iterator:
        k=tuple(r[n] for n in keys)
        assert k not in db,k
        db[k]=r
    return db


def validate_checksum_file(path,root):
    n=0
    for line in path.read_text(encoding='utf8').splitlines():
        expected,name=line.split('  ',1)
        p=(root/name).resolve()
        assert p.is_relative_to(root) and checksum(p)==expected,name
        n+=1
    assert n
    return n


def protocol():
    plan=read_json(ROOT/'design/lock.json')
    for name,h in plan['checksums'].items():
        assert checksum(ROOT/name)==h,name
    for form in ['study','comparison']:
        validate_checksum_file(ROOT/'design'/(form+'-selection.sha256'),ROOT)
    seeds=sum(plan['seeds'].values(),[])
    starts=[k for g in plan['starts'].values() for k,a,b in g]
    assert len(set(starts))==len(starts) and len(set(seeds))==len(seeds)
    assert read_json(E/'advance/choice.json')=={'PPO':3}
    fresh=read_json(ROOT/'design/motor.json')
    assert set(fresh['seeds']).isdisjoint(seeds)
    assert set(k for k,a,b in fresh['timing']).isdisjoint(starts)
    return plan,fresh


def training(base,seed,roster):
    hashes={}
    starts,first,init=set(),set(),set()
    for letter in roster:
        folder=base/'PPO'/(str(seed)+'_'+CAMPS[letter])
        done=read_json(folder/'done.json')
        cfg=read_json(folder/'config.json')
        assert done['rounds']==1024 and cfg['camp']==CAMPS[letter]
        close(cfg['width'],.2)
        close(cfg['rate'],.0003)
        init.add(cfg['init'])
        starts.add(done['poses'])
        if letter!='B':
            first.add(done['initial_worlds'])
        hashes[letter]=checksum(folder/'1024.pt')
        count=changes=0
        for count,r in enumerate(rows(folder/'metrics.csv'),1):
            assert int(r["round"])==count and int(r['optimizer'])==120*count
            assert int(r['steps'])==1536*count
            n=tuple(int(r[k]) for k in 'EMBS')
            assert n==((1536,0,0,0) if letter=='B' else (768,256,256,256))
            changes+=int(r['changes'])
        assert count==1024 and (changes>0)==(letter=='J')
    assert len(init)==len(starts)==len(first)==1
    assert len(set(hashes.values()))==len(roster)
    return hashes


def medals(nat,seed,start,meets):
    """Use sorted occupied places, averaging their points for ties."""
    orders=sorted(code for key,c,code in nat if key==start and c=='J' and len(code)==4)
    assert len(orders)==6
    for order in orders:
        points=dict.fromkeys(CAMPS,0)
        for script in ['000','010','020','030',order]:
            cm={letter:round(100*float(nat[start,letter,script]['finish'])) for letter in CAMPS}
            ranked=sorted(cm.values(),reverse=True)
            for c in CAMPS:
                points[c]+=stats.mean(3-i for i,z in enumerate(ranked) if z==cm[c])
        assert sum(points.values())==30
        for c,s in points.items():
            entry=meets[str(seed),start,order,CAMPS[c]]
            close(s,entry['points'])
            assert 1+sum(z>s for z in points.values())==int(entry['place'])
            assert int(entry['gold'])==int(s==max(points.values()))
            assert int(entry['solo'])==int(s==max(points.values()) and list(points.values()).count(s)==1)


def examine(seed,bank,replication,outputs,meets,crossed=False):
    base=E/('replication' if replication else 'study')
    folder=E/'banks'/str(seed) if crossed else (base if replication else E)/'analysis'/str(seed)
    alphabet='AJ' if replication or crossed else 'BAJ'
    proof=read_json(folder/'verified.json')
    assert proof['transposed_rejected'] is True and proof['bitwise_handoffs'] is True
    for name,h in proof['hashes'].items():
        assert checksum(folder/name)==h
    hashes=training(base,seed,alphabet)
    forks=index(rows(folder/'forks.csv'),'start','u','v','donor','controller','change')
    nat=index(rows(folder/'races.csv'),'start','camp','track')
    assert len(forks)==48*len(bank)==proof['branches']
    assert len(nat)==(20 if replication or crossed else 48)*len(bank)==proof['races']
    clock={str(k):(a,b) for k,a,b in bank}
    for (start,c,track),r in nat.items():
        assert r['seed']==str(seed) and r['weights']==hashes[c]
        assert (int(r['a']),int(r['b']))==((64,192) if len(track)==4 else clock[start])
        close(r['finish'],r['return_m'])
        close(r['recovery'],float(r['post'])-float(r['end_change']))
    sources=defaultdict(set)
    for (start,u,v,d,c,changed),r in forks.items():
        assert r['seed']==str(seed)
        assert r['donor_hash']==hashes[d] and r['controller_hash']==hashes[c]
        assert (int(r['a']),int(r['b']))==clock[start]
        assert sorted([u,v])==['0',r['x']]
        sources[start,u,d].add(r['snapshot'])
        close(r['recovery'],float(r['post'])-float(r['end_change']))
        ref=nat[start,d,u+(v if int(changed) else u)+u]
        close(r['x_a'],float(ref['x0'])+float(ref['x_a']))
        if d==c:
            for cut in CUTS:
                close(float(r[cut])+(float(ref['x_a']) if cut!='recovery' else 0),ref[cut])
    assert len(sources)==8*len(bank) and all(len(x)==1 for x in sources.values())
    per_event=defaultdict(list)
    for start in clock:
        if not replication and not crossed:
            medals(nat,seed,start,meets)
        for code,label in zip('123',WORLDS):
            for cut in CUTS:
                def gap(track):
                    return float(nat[start,'J',track][cut])-float(nat[start,'A',track][cut])
                P=gap('0'+code+'0')
                reverse=gap(code+'0'+code)
                G=(gap('000')+gap(code*3))/2
                W=(P+reverse)/2
                C=S=I=0.
                for u,v in [('0',code),(code,'0')]:
                    def effect(dc):
                        def value(t):
                            return float(forks[start,u,v,dc[0],dc[1],t][cut])
                        return value('1')-value('0')
                    aa,aj,ja,jj=map(effect,['AA','AJ','JA','JJ'])
                    close(jj-aa,gap(u+v+u)-gap(u*3))
                    interaction=jj-aj-ja+aa
                    C+=(aj-aa+interaction/2)/2
                    S+=(ja-aa+interaction/2)/2
                    I+=interaction/2
                close(C+S,W-G)
                metrics=dict(P=P,reverse=reverse,G=G,W=W,T=W-G,C=C,S=S,I=I,
                             TE=P-gap('000'),TX=reverse-gap(code*3))
                for c in alphabet:
                    metrics[CAMPS[c]]=float(nat[start,c,'0'+code+'0'][cut])
                for event in (label,'All'):
                    per_event[event,cut].append(metrics)
    for (event,cut),items in per_event.items():
        report=outputs[str(seed),event,cut]
        for key in items[0]:
            close(report[key],stats.mean(r[key] for r in items))
    return len(nat),len(forks)


def check_cohort(plan,fresh,repeat=False):
    seeds=fresh['seeds'] if repeat else plan['seeds']['study']
    bank=fresh['timing'] if repeat else plan['starts']['study']
    data=index(rows(T/('repeat_pairs.csv' if repeat else 'seed_event.csv')),'seed','event','cut')
    stats_table=index(rows(T/('repeat_estimates.csv' if repeat else 'contrasts.csv')),'event','cut','metric')
    meets={} if repeat else index(rows(T/'meets.csv'),'seed','start','order','camp')
    assert len(data)==len(seeds)*4*5
    if not repeat:
        assert len(meets)==8*16*6*3
    totals=[examine(seed,bank,repeat,data,meets) for seed in seeds]
    for (event,cut,key),r in stats_table.items():
        values=[float(data[str(seed),event,cut][key]) for seed in seeds]
        loo=[stats.mean(values[:i]+values[i+1:]) for i in range(len(values))]
        close(stats.mean(values),r['mean'])
        close(stats.median(values),r['median'])
        close(min(loo),r['loo_min'])
        close(max(loo),r['loo_max'])
        assert int(r['positive'])==sum(q>0 for q in values)
    p=stats_table["All","finish","P"]
    t=stats_table["All","finish","T"]
    print('Replication' if repeat else 'Track study',len(seeds),'pairs,',sum(n for n,b in totals),
          'races,',sum(b for n,b in totals),'branches. All-event P %.4f, T %.4f'%(float(p['mean']),float(t['mean'])))
    if repeat:
        m=stats_table['Sleepy','finish','T']
        verdict=read_json(E/'replication/result.json')
        assert verdict['passes']==(int(m['positive'])>=12 and float(m['mean'])>=1.)


def check_banks(plan,fresh):
    manifest=read_json(E/'banks/protocol.json')
    assert manifest['plan']==checksum(ROOT/'design/BANK_CHECK.md')
    old,new='study','replication'
    cohorts={old:plan['seeds']['study'],new:fresh['seeds']}
    panels={old:plan['starts']['study'],new:fresh['timing']}
    assert cohorts==manifest['seeds'] and panels==manifest['starts']
    allpairs=list(rows(T/'bank_pairs.csv'))
    assert len(allpairs)==2*24*4*5
    cells=index(rows(T/'bank_cells.csv'),'cohort','panel','event','cut','metric')
    assert len(cells)==2*2*4*5*16
    for cohort in cohorts:
        diagonal=T/('seed_event.csv' if cohort==old else 'repeat_pairs.csv')
        assert manifest[cohort]==checksum(diagonal)
        original=index(rows(diagonal),'seed','event','cut')
        for panel in panels:
            group=index((x for x in allpairs if x['panel']==panel and x['cohort']==cohort),
                        'seed','event','cut')
            assert group.keys()==original.keys()
            assert {int(k[0]) for k in group}==set(cohorts[cohort])
            if cohort!=panel:
                for s in cohorts[cohort]:
                    examine(s,panels[panel],cohort==new,group,None,crossed=True)
            for (c,b,event,cut,k),info in cells.items():
                if (cohort,panel)!=(c,b):
                    continue
                scores=[float(group[str(s),event,cut][k]) for s in cohorts[c]]
                if cohort==panel:
                    for s,v in zip(cohorts[c],scores):
                        close(v,original[str(s),event,cut][k])
                close(info['mean'],stats.mean(scores))
                close(info['median'],stats.median(scores))
                close(info['sd'],stats.stdev(scores))
                close(info['positive'],sum(q>0 for q in scores))
    decomposition=index(rows(T/'bank_check.csv'),'event','metric')
    assert len(decomposition)==36
    for (event,k),r in decomposition.items():
        def value(c,p):
            return float(cells[c,p,event,'finish',k]['mean'])
        a,b,c,d=[value(*z) for z in ((old,old),(old,new),(new,old),(new,new))]
        for key,n in zip(('old_old','old_new','new_old','new_new'),(a,b,c,d)):
            close(r[key],n)
        change=d-b-c+a
        close(r['interaction'],change)
        close(r['total'],d-a)
        close(r['cohort'],c-a+change/2)
        close(r['starts'],b-a+change/2)
        close(r['total'],float(r['cohort'])+float(r['starts']))
    print('Verified 24 pairs on exchanged starts and all 36 between-study comparisons.')


def comparisons(plan):
    results=index(rows(T/'algorithm_seed.csv'),'method','seed','round')
    for (method,s,t),row in results.items():
        folder=E/'compare'/method/(s+'_Jolt')
        raw=list(rows(folder/('val'+t+'.csv')))
        assert len(raw)==100 and len(set(r['start'] for r in raw))==10
        fixed=[float(r["metres"]) for r in raw if len(set(r["track"]))==1]
        change=[float(r["metres"]) for r in raw if len(set(r["track"]))>1]
        assert (len(fixed),len(change))==(40,60)
        close(row["score"],(stats.mean(fixed)+stats.mean(change))/2)
    wins=0
    for seed in plan['seeds']['compare']:
        values={m:float(results[m,str(seed),'512']['score']) for m in ['PPO','MC','Baseline','TD']}
        wins+=sum(values['PPO']>values[m] for m in ('MC','Baseline','TD'))
    print('Four-method comparison.',len(results),'measured checkpoints. PPO won',wins,'of 15 matches.')



def gait_panel(data,keys):
    """Compute selection criteria from individual trials, including each failed run."""
    assert sorted(int(r['key']) for r in data)==list(keys)
    for obs in data:
        ok=int(obs['finish'])==1
        assert not ok or float(obs['seconds'])==20
        gait=float(obs['metres'])>=50 and int(obs['changes'])>=20 and int(obs['late'])>=4
        assert int(obs['goal'])==int(ok and gait)
    avg=lambda k:stats.mean(float(r[k]) for r in data)
    share=[float(r['lead_right']) for r in data]
    return dict(finish=avg('finish'),goal=avg('goal'),metres=avg('metres'),
        median_sustained=stats.median(int(r['sustained']) for r in data),
        median_balance=stats.median(min(x,1-x) for x in share))


def inspect_stage(folder,expected):
    walks=E/'walk'
    panel=read_json(folder/'policies.json')
    assert panel['keys']==list(expected)
    data=defaultdict(list)
    for r in rows(folder/'results.csv'):
        data[r['name'],int(r['round'])].append(r)
    scores=index(rows(folder/'summary.csv'),'name','round')
    assert len(scores)==len(panel['candidates'])==len(data)
    for spec in panel['candidates']:
        name,t=spec['name'],spec['round']
        if name in ('upright','alternating'):
            ck=ROOT/'live/reference'/(name+'.pt')
        elif name=='shared':
            ck=ROOT/'live/legs/training'/(str(t)+'.pt')
        elif name in ('noise1','noise2'):
            ck=ROOT/'live/partner'/name/(str(t)+'.pt')
        else:
            ck=walks/name/(str(t)+'.pt')
        assert checksum(ck)==spec['sha']
        r=scores[name,str(t)]
        for k,v in gait_panel(data[name,t],expected).items():
            close(r[k],v)
    return panel['candidates']


def check_screening(family):
    walks=E/'walk'
    stage=walks/('validate_'+family)
    panel=inspect_stage(stage,range(82101,82131))
    names=0
    def order(r):
        return (*[-float(r[k]) for k in ('goal','finish','metres','median_sustained','median_balance')],
            int(r['round']),r['name'])
    for f in (walks/family).glob('*/check.csv'):
        name=str(f.parent.relative_to(walks))
        groups=defaultdict(list)
        for r in rows(f):
            groups[int(r['round'])].append(r)
        obs=[dict(name=name,round=t,**gait_panel(d,range(82001,82006))) for t,d in groups.items() if len(d)==5]
        assert [r['round'] for r in sorted(obs,key=order)[:2]]==[x['round'] for x in panel if x['name']==name],name
        names+=1
    assert names*2==len(panel)
    by_name={}
    for r in sorted(rows(stage/'summary.csv'),key=order):
        by_name.setdefault(r['name'],int(r['round']))
    return [[k,v] for k,v in list(by_name.items())[:4 if family=='repeat' else 2]]


def check_lengths():
    exp=E/'lengths'
    control=read_json(exp/'panel.json')
    assert control['plan']==checksum(ROOT/'design/LENGTHS.md')
    for name,sha in control['roster'].items():
        assert checksum(ROOT/'live/roster'/(name+'.json'))==sha
    starts=range(89501,89521)
    assert list(starts)==control['keys'] and control['durations']==[20,40,60,80,100]
    assert control['names']==['Blitz','Atlas','Jolt','Biped']
    data=index(rows(exp/'lanes.csv'),'name','key','seconds')
    summary=index(rows(T/'lengths.csv'),'name','seconds')
    assert len(data)==400 and len(summary)==20
    for key in map(str,starts):
        for block in (['Biped'],list(CAMPS.values())):
            assert len({data[n,key,str(d)]['start'] for d in control['durations'] for n in block})==1
    for name in control['names']:
        for d in map(str,control['durations']):
            agg=summary[name,d]
            part=[data[name,str(k),d] for k in starts]
            assert len(part)==int(agg['n'])
            for k in ('metres','first20_m'):
                close(agg[k],stats.mean(float(r[k]) for r in part))
            if d=='20':
                for r in part:
                    close(r['metres'],r['first20_m'])
            if name=='Biped':
                assert all(int(r['finish'])<=int(r['first20']) for r in part)
                close(agg['through_20s'],sum(int(r['first20']) for r in part))
                close(agg['finish'],sum(int(r['finish']) for r in part))
                close(agg['changes'],stats.median(int(r['changes']) for r in part))
                close(agg['survival'],stats.mean(float(r['survival']) for r in part))
            else:
                close(agg['inverted_fraction'],stats.mean(float(r['inversion']) for r in part))
    print('Verified 400 Live runs across five durations and matched initial states.')


def check_reliability():
    dest=E/'walk/reliability'
    setup=read_json(dest/'protocol.json')
    assert setup['keys']==list(range(95001,95501)) and setup['stress']==setup['keys'][:100]
    assert setup['plan']==checksum(ROOT/'design/RELIABILITY.md')
    assert checksum(ROOT/'live/roster/walker-2.pt')==setup['model']
    db=index(rows(dest/'races.csv'),'key','gain')
    results=index(rows(T/'reliability.csv'),'gain','n')
    assert len(db)==700 and len(results)==4
    for key in map(str,setup['stress']):
        assert len({db[key,g]['direction'] for g in '124'})==1
        assert len({db[key,g]['start'] for g in '124'})==3
    for gain,n in [('1',500),('1',100),('2',100),('4',100)]:
        r=results[gain,str(n)]
        tests=[db[str(k),gain] for k in setup['keys'][:n]]
        assert all(float(row['seconds'])==20 or row['finish']=='0' for row in tests)
        close(r['finish'],sum(int(a['finish']) for a in tests))
        close(r['metres'],stats.mean(float(a['metres']) for a in tests))
        assert sum(int(v) for k,v in r.items() if k.startswith('falls_to_'))==n-int(r['finish'])
        for width in ('1','4','8'):
            vals=[x for x in tests if x['finish']=='1' and float(x['metres'])>=50 and
                  int(x['changes'+width])>=20 and int(x['late'+width])>=4]
            close(r['goal'+width],len(vals))
            close(r['median_changes'+width],stats.median(int(x['changes'+width]) for x in tests))
    print('Walker persistence checked on 500 new starts with 200 paired perturbations.')


def check_walk():
    walks=E/'walk'
    saved=read_json(walks/'selected.json')
    validation=walks/'confirmation'
    assert set(saved['validation'])=={'scale','stability','step','windows','upright3','repeat'}
    for family,advanced in saved['validation'].items():
        assert advanced==check_screening(family),family
    inspect_stage(validation,range(82501,82601))
    fixed=inspect_stage(walks/'test',range(83001,83101))
    assert [[r['name'],r['round']] for r in fixed]==saved['test']
    assert [r['sha'] for r in fixed]==saved['models']
    assert checksum(validation/'results.csv')==saved['measurements']
    assert saved['keys']==list(range(83001,83101))
    assert sorted(list(set(int(r['key']) for r in rows(validation/'results.csv'))))==list(range(82501,82601))
    assert len(saved['test'])==len(saved['models'])
    chosen=tuple(saved['chosen'])
    eligible={(name,int(t)) for names in saved["validation"].values() for name,t in names}
    def ranking(r):
        tie=tuple(-float(r[k]) for k in ('goal','finish','metres','median_sustained','median_balance'))
        return (*tie,int(r['round']),r['name'])
    potential=[r for r in rows(validation/'summary.csv') if (r['name'],int(r['round'])) in eligible]
    assert len(potential)==len(eligible)
    top=min(potential,key=ranking)
    assert (top['name'],int(top['round']))==chosen
    data=index(rows(walks/'test/results.csv'),'name','round','key')
    tested=index(rows(T/'walker_test.csv'),'name','round')
    assert len(data)==100*len(tested)==100*len(saved['test'])
    for n,t in saved['test']:
        r=tested[n,str(t)]
        items=[data[n,str(t),str(k)] for k in saved['keys']]
        assert int(r['classroom'])==int((n,t)==chosen)
        for obs in items:
            goal=int(obs['finish'])==1 and float(obs['metres'])>=50 and int(obs['changes'])>=20 and int(obs['late'])>=4
            assert int(obs['goal'])==int(goal)
            assert not int(obs['finish']) or float(obs['seconds'])==20
        for k in ['finish','goal','metres','changes','sustained','seconds']:
            close(r[k],stats.mean(float(x[k]) for x in items))
        close(r['median_changes'],stats.median(int(x['changes']) for x in items))
    v=tested[chosen[0],str(chosen[1])]
    roster=ROOT/'live/roster'
    walk=read_json(roster/'walker.json')
    assert (walk['source'],walk['round'])==chosen
    assert checksum(walks/'selected.json')==walk['selection']
    for f,h in walk['hashes'].items():
        assert checksum(roster/f)==h
    assert checksum(roster/'walker-2.pt')==checksum(walks/chosen[0]/(str(chosen[1])+'.pt'))
    print('Walker:',chosen[0],chosen[1],round(float(v['finish'])*100),'finishes,',round(float(v['goal'])*100),'full goals in 100 starts.')


def check_walker_forks():
    directory=E/'walk/replication'
    design=read_json(directory/'protocol.json')
    assert checksum(ROOT/'design/WALKER_REPLICATION.md')==design['plan']
    assert design['seeds']==list(range(63801,63809))
    assert design['keys']==list(range(95601,95701))
    runs=inspect_stage(directory/'review',design['keys'])
    assert len(runs)==24
    raw=index(rows(directory/'review/summary.csv'),'name')
    pairs=index(rows(T/'walker_forks.csv'),'seed')
    assert len(pairs)==8
    unique=set()
    for seed in design['seeds']:
        home=directory/str(seed)
        r=pairs[str(seed),]
        base=read_json(home/'parent/done.json')['final']
        unique.add(base)
        for arm,n,rate in [('parent',1024,.0001),('reduced',480,.00003),('constant',480,.0001)]:
            cfg=read_json(home/arm/'config.json')
            assert cfg['args']['seed']==seed+100*(arm!='parent')
            assert cfg['args']['learning_rate']==rate
            assert cfg['cfg']['scaled'] and cfg['cfg']['rounds']==n
            if arm!='parent':
                assert cfg['init']==base and cfg['cfg']['prior']==1024
            item=raw['replication/'+str(seed)+'/'+arm,]
            assert int(item['round'])==n and int(item['n'])==100
            for k in ('goal','finish'):
                close(r[arm+'_'+k],float(item[k])*100)
            close(r[arm+'_m'],item['metres'])
        for k in ('goal','finish','m'):
            close(r['difference_'+k],float(r['reduced_'+k])-float(r['constant_'+k]))
        hashes=read_json(home/'reduced/rollout.json')
        assert hashes==read_json(home/'constant/rollout.json')
        assert set(hashes)=={'observations','actions','rewards','episode_starts',
                             'values','log_probs','advantages','returns'}
        assert all(len(s)==64 for s in hashes.values())
    assert len(unique)==8
    summary=index(rows(T/'walker_forks_summary.csv'),'metric')
    assert len(summary)==12
    for (metric,),a in summary.items():
        x=[float(r[metric]) for r in pairs.values()]
        for field,f in [('mean',stats.mean),('median',stats.median),('min',min),('max',max),
                        ('sd',stats.stdev),('positive',lambda x:sum(y>0 for y in x)),
                        ('negative',lambda x:sum(y<0 for y in x)),('zero',lambda x:x.count(0))]:
            close(a[field],f(x))
        if a['passed']!='':
            close(a['passed'],sum(y>=95 for y in x))
    print('Walker learning rates: 8 independent forks, 16 matched rollouts and 2,400 races verified.')


def check_duplicate():
    """The optional clean-tree re-creation is QA and must remain outside the study."""
    base=ROOT/'generated/validation/tuning'
    if not (base/'verified.json').is_file():
        return
    copies=read_json(base/'verified.json')
    assert {r['camp'] for r in copies}=={'Atlas','Jolt'} and len(copies)==2
    for item in copies:
        camp=item['camp']
        trial=base/camp
        assert item['seed']==30011 and item['setting']==3
        assert checksum(trial/'metrics.csv')==item['log_hash']
        original=[]
        for stage in ('grid','advance'):
            path=E/stage/'PPO3'/('30011_'+camp)
            original+=list(rows(path/'metrics.csv'))
        actual=list(rows(trial/'metrics.csv'))
        assert len(actual)==len(original)==item['matching_rounds']==512
        assert set(item['matching_columns'])==set(actual[0])-{'cpu','wall','optimize'}
        for a,b in zip(original,actual):
            assert all(a[k]==b[k] for k in item['matching_columns'])
        assert read_json(trial/'done.json')['final']==read_json(path/'done.json')['final']==item['endpoint']
        assert set(item['matching_checkpoints'])=={int(p.stem) for p in trial.glob('*.pt')}
    print('Uninterrupted tuning pair matched 1,024 archived training rows excluding timing.')


def check_ledger():
    ledger=index(rows(T/'ledger.csv'),'path')
    total=index(rows(T/'compute.csv'),'stage')
    names={str(path.parent.relative_to(E)) for path in E.rglob('done.json')}
    assert len(ledger)==len(names)==297
    assert {k[0] for k in ledger}==names
    assert {v['phase'] for v in ledger.values()}|{'all'}=={k[0] for k in total}
    for (name,),entry in ledger.items():
        path=E/name
        done=read_json(path/'done.json')
        params=read_json(path/'config.json')
        phase=entry['phase']
        cfg=params['args'] if phase=='walk' else params['settings'] if phase=='endurance' else params
        n=2048 if phase=='walk' else 2400 if phase=='endurance' else 1536
        log=path/('monitor.csv' if phase=='walk' else 'metrics.csv')
        count=0
        with log.open() as inp:
            header=next(inp).strip().split(',')
            assert header[:2]==['round','steps']
            for line in inp:
                count+=1
                rnd,steps=line.split(',',2)[:2]
                assert int(rnd)==int(done.get('offset',0))+count
                assert int(steps)==int(rnd)*n
        assert count==int(entry['rounds_added']) and int(entry['decisions'])==count*n
        assert int(entry['updates'])*cfg['batch_size']==count*n*cfg['n_epochs']
        assert int(entry['prior_rounds'])==int(params['cfg'].get('prior',0) if phase=='walk' else done.get('offset',0))
        assert checksum(path/(rnd+'.pt'))==entry['sha256']
        close(done['wall'],entry['wall_seconds'])
    for (stage,),r in total.items():
        subset=[v for v in ledger.values() if stage in ('all',v['phase'])]
        assert int(r['segments'])==len(subset)
        for key in ('decisions','updates'):
            assert int(r[key])==sum(int(x[key]) for x in subset)
        close(r['summed_worker_hours'],sum(float(x['wall_seconds']) for x in subset)/3600)
    print('Training ledger, update counts and 297 endpoint hashes verified.')


def reward_trials(reward):
    base=E/'credit'
    case=index(rows(T/'credit_case.csv'),'objective')
    scripts={'000','111','222','333','010','101','020','202','030','303'}
    plan=read_json(base/'plan.json')
    assert plan['seeds']==[75217+41*i for i in range(8)]
    assert [r[0] for r in plan['keys']]==list(range(944000,944012))
    assert all(48<=a<=88 and 144<=b<=184 for _,a,b in plan['keys'])
    names=('distance','effort','upright')
    fields=('metres','score','inverted','effort','drag','gain_removed')
    kept=0
    for seed in [40091]+[75217+41*i for i in range(8)]:
        folders=[base/k/str(seed) for k in names]
        assert all(read_json(p/'first.json')==read_json(folders[0]/'first.json') for p in folders)
        raw={k:index(rows(p/'evaluation.csv'),'start','track') for p,k in zip(folders,names)}
        expected=({('88401','222')} if seed==40091 else
                  {(str(i),t) for i in range(944000,944012) for t in scripts})
        if seed==40091:
            assert read_json(folders[0]/'done.json')['final']==read_json(E/'study/PPO/40091_Atlas/done.json')['final']
        for name,table in raw.items():
            assert set(table)==expected
            for key,r in table.items():
                kept+=1
                assert r['objective']==name and r['seed']==str(seed)
                assert r['group']==('fixed' if len(set(key[1]))==1 else 'switch')
                value=float(r['metres'])
                close(value,float(r['score'])+float(r['gain_removed']))
                cost=float(r['effort'])
                assert 0<=cost<=6*256 and float(r['gain_removed'])>=0
                target={'distance':value,'effort':value-.005*cost,'upright':float(r['score'])}[name]
                close(r['training_objective'],target,1.e-5)
                for col in ('inverted','drag'):
                    samples=20*float(r[col])
                    close(samples,round(samples))
                    assert 0<=samples<=256
                if seed==40091:
                    for field in fields:
                        close(r[field],case[name,][field])
            if seed!=40091:
                for group,n in [('fixed',48),('switch',72),('ice',12)]:
                    subset=[r for r in table.values() if r['group']==group or
                            (group=='ice' and r['track']=='222')]
                    assert len(subset)==n
                    for field in fields:
                        close(stats.mean(float(r[field]) for r in subset),reward[str(seed),name,group][field])
    assert kept==2883
    print('Recomputed three reward objectives on 2,880 fresh trials and three separate selected-case runs.')


def check_labs():
    noise=list(rows(T/'noise_seed.csv'))
    ref=index(rows(T/'algorithm_seed.csv'),'method','seed','round')
    assert len(noise)==15
    for e in noise:
        base=ref['PPO',e['seed'],'512']
        close(float(e['deterministic'])-float(base['score']),e['vs_control'])
        close(float(e['deterministic'])-float(e['sampled']),e['det_minus_sample'])
        if float(e['log_std'])==-.5:
            close(e['deterministic'],base['score'])
    variance=list(rows(T/'variance_seed.csv'))
    assert len(variance)==15
    for v in variance:
        assert int(v['batches'])==32
        close(float(v['baseline'])/float(v['mc']),v['ratio'])
    settings=list(rows(T/'components_seed.csv'))
    assert len(settings)==25
    for r in settings:
        close(float(r['score'])-float(ref['PPO',r['seed'],'512']['score']),r['paired'])
        assert int(r['updates'])==12*512*int(r['passes'])
    more=index(rows(T/'mc_extended_test.csv'),'seed','method')
    assert len(more)==15
    for (s,m),r in more.items():
        close(r['gap'],float(r['score'])-float(more[s,'PPO']['score']))
    reward=index(rows(T/'credit_seed.csv'),'seed','objective','group')
    assert len(reward)==8*3*4
    reward_trials(reward)
    for (s,a,g),r in reward.items():
        close(r['metres'],float(r['score'])+float(r['gain_removed']))
        for m in ['metres','score','inverted']:
            close(r['gap_'+m],float(r[m])-float(reward[s,'distance',g][m]))
            if g=='overall':
                close(r[m],(float(reward[s,a,'fixed'][m])+float(reward[s,a,'switch'][m]))/2)
    v=read_json(E/'credit/verdict.json')
    z=[float(r['gap_score']) for (s,a,g),r in reward.items() if a=='upright' and g=='overall']
    close(stats.mean(z),v['gain'])
    assert sum(q>0 for q in z)==v['positive']
    close(stats.mean(float(r['gap_inverted']) for (s,a,g),r in reward.items() if a=='upright' and g=='overall'),v['inverted'])
    assert (v['gain']>=1 and v['positive']>=6 and v['inverted']<=-.25)==v['promising']
    roster=ROOT/'live/roster'
    cats=read_json(roster/'cats.json')
    win=min(rows(T/'endurance_curve.csv'),key=lambda r:(-float(r['metres']),int(r['epoch'])))
    assert int(win['epoch'])==cats['epoch'] and cats['seed']==101
    for camp,h in cats['hashes'].items():
        assert checksum(roster/(camp+'.pt'))==h==checksum(E/'endurance'/('101_'+camp)/(str(cats['epoch'])+'.pt'))
    print('Exploration, gradient variance, other comparison scores, reward study and Live roster verified.')


def live_shows(check_video):
    folder=ROOT/'generated/display/20-81001'
    if not folder.exists():
        assert not check_video
        return
    modes=('Qualifier','Moon Bounce','Butter Track','Sleepy Leg','Medley',
           'Legs','Partner','Biped','Hurdles','Swimmer','Shuffle','Crowd control','Relay')
    panel={}
    for mode in modes:
        path=folder/mode.replace(' ','_')
        row=read_json(path/'race.json')
        panel[mode]=row
        assert row['plan']['mode']==mode and row['plan']['seconds']==20
        assert row['plan']['trained_seconds']==20 and len(row['state_action_sha256'])==(6 if mode=='Relay' else 3)
        assert len(row['tape'])==(0 if mode in ('Legs','Partner','Biped','Swimmer') else 400)
        for k,sha in row['files'].items():
            assert checksum(ROOT/'live'/k)==sha
        if mode in modes[:5]:
            assert sum(row['points'])==6 and not row['inputs']
        elif mode in ('Hurdles','Crowd control','Shuffle','Relay'):
            assert row['inputs']==[[25,'physics',1,25]]+([[25,'swap',1,2]] if mode=='Relay' else [])
    assert len(list(folder.glob('*/*.jpg')))==43
    for key,events in [('cup',modes[:5]),('legs',modes[5:8])]:
        file=ROOT/'generated/showreel'/('live-'+key+'.mp4')
        data=folder/('live-'+key+'.json')
        if not data.exists() and not check_video and not file.exists():
            continue
        d=read_json(data)
        assert d['frames']==len(events)*1400 and d['seconds']==len(events)*28
        totals=[0,0,0]
        assert len(d['chapters'])==len(events)
        for i,(chapter,mode) in enumerate(zip(d['chapters'],events)):
            race=panel[mode]
            assert chapter['state_action_sha256']==race['state_action_sha256']
            assert chapter['metres']==race['metres'] and chapter['frame']==i*1400
            assert chapter['key']==race['plan']['key'] and chapter['mode']==mode
            if key=='cup':
                totals=[a+b for a,b in zip(totals,race['points'])]
                assert chapter['totals']==totals
        if check_video or file.exists():
            assert checksum(file)==d['sha256']
    print('Live exhibition inputs, local weights and saved displays verified.')


def media(check_video):
    folder=ROOT/'generated/media'
    video=ROOT/'stadium/video'
    if not folder.is_dir():
        assert not check_video
        return
    clips=['qualifier','moon','butter','sleepy','medley','reverse','methods','physics','ghost','swap',
           'growth','loophole','rewards','stride','cup-ice','cup-moon']
    for tag in clips:
        data=read_json(folder/(tag+'.json'))
        close(data['frames'],50*float(data['seconds']))
        if check_video or (video/(tag+'.mp4')).is_file():
            assert checksum(video/(tag+'.mp4'))==data['sha256'],tag
    second=read_json(ROOT/'stadium/cache/rewards.json')
    first=read_json(ROOT/'stadium/cache/loophole.json')
    assert second['seed']==first['seed']==88401 and second['case_seed']==40091
    assert second['scoring_frequency']==20 and second['chosen_after_inversion']
    assert second['paths'][1]==first['paths'][1] and len(set(second['paths']))==3
    case=index(rows(T/'credit_case.csv'),'objective')
    assert len(second['readings'])==len(case)==3
    for i,(r,k) in enumerate(zip(second['readings'],('effort','distance','upright'))):
        assert k==r['reward'] and second['actors']['1024.pt_'+str(i)]==checksum(E/'credit'/k/'40091/1024.pt')
        close(second['metres'][i],r['metres'])
        for field in ('metres','score','inverted'):
            close(r[field],case[k,][field])
    def frames(t):
        return (folder/(t+'.md5')).read_text().splitlines()
    for cup,ending in [('cup-ice','reverse'),('cup-moon','medley')]:
        expected=sum((frames(t) for t in ['qualifier','moon','butter','sleepy',ending]),[])
        assert len(expected)==6390 and expected==frames(cup)
    print('The frame digests of both Cups match the five individual races in order.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',action='store_true',help='Only the original race and four-method comparisons.')
    p.add_argument('--files',action='store_true',help='Compare all files in a packaged archive against SHA256SUMS.')
    p.add_argument('--videos',action='store_true',help='Require and hash every encoded video, including the alternative Cup.')
    args=p.parse_args()
    if args.files:
        print('Checked',validate_checksum_file(ROOT/'SHA256SUMS',ROOT),'files.')
    plan,fresh=protocol()
    check_cohort(plan,fresh)
    comparisons(plan)
    if not args.original:
        check_cohort(plan,fresh,True)
        check_banks(plan,fresh)
        check_walk()
        check_lengths()
        check_reliability()
        check_walker_forks()
        check_ledger()
        check_duplicate()
        check_labs()
        media(args.videos)
        live_shows(args.videos)
    print('Independent read-only checks passed.')


if __name__=='__main__':
    main()

