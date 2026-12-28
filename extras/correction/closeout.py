"""Bounded end-of-campaign posting. Only release a small, verified, non-raw report."""
import csv, io, json, math, os, re, subprocess, time
from pathlib import Path
from .provenance import OUT, LOCAL, EXTRAS, check, checksum
from .ledger import atomic,keyfile
from .inventory import read
from .contracts import STUDIES,SEEDS,START,END,GRID,branch

BRANCH='research/scientific-correction-v2'
LOCAL_BRANCH='research/access-integrity-413'
REMOTE='git@github.com:waseem-m/the-impossible-olympics.git'
TARGET='docs/rl-study/corrected-replication'
REPORT=OUT/'reports'
def git(*args):
    return subprocess.check_output(['git',*args],cwd=EXTRAS.parent,timeout=75,text=True,
           env={**os.environ,'GIT_TERMINAL_PROMPT':'0','GIT_SSH_COMMAND':'ssh -o BatchMode=yes -o ConnectTimeout=10'}).strip()
def validate(text):
    if any(z in text for z in ['/home/','/mnt/','/tmp/','file://','private_key','ssh-','ghp_','github_pat_']):
        raise ValueError('machine-local or private material')
    if len(text)>5000000:raise ValueError('unexpected report size')
    return text
def percent(x):
    return '—' if x is None else f'{x*100:+.2f}%'
def table(source,fields):
    with source.open(newline='') as stream:raw=list(csv.DictReader(stream))
    if not raw:raise ValueError(source)
    rows=io.StringIO(newline='')
    writer=csv.DictWriter(rows,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    for r in raw:
        if any(v and v[0] in ('=','+','@','\t','\n') for v in (r[k] for k in fields)):
            raise ValueError('unsafe spreadsheet cell')
        writer.writerow({k:r[k] for k in fields})
    return validate(rows.getvalue()),raw

def cells():
    return {(g,s,a,t,n,u) for stage in STUDIES for g,s,ages in branch(stage) for a in ages
            for t in ('dev','validation') for n in (24,48) for u in ('nominal','ordinary','hard')}

def required_proofs(stage):
    names=['protocol','selection','selection-inputs','extension','confirmation-lock',
           'confirmed-receipts','complete','verdict']
    if stage in ('II','III'):names.append('interactions')
    return {f'studies/{stage}/{k}.json' for k in names}

def output_hashes(root):
    names={'index.html','demonstration.html','paired-timing.json','timing.html','historical-audit.json','original-III-eligibility.json',
           'trajectory.csv','stability.csv','stability-seeds.csv'}
    names.update(f'{s}-{k}' for s in STUDIES for k in ('confirmation.csv','selection.csv','finding.json','pairs.csv'))
    names.update(f'{s}-{k}.csv' for s in ('II','III') for k in ('interactions','interaction-means'))
    return {k:checksum(root/k) for k in names}

def verify_cells(rows,checkpoints):
    got=set()
    for r in rows:
        g,s,a=r['career'],int(r['seed']),int(r['age'])
        got.add((g,s,a,r['split'],int(r['metres']),r['tier']))
        check(r['actor'],checkpoints[f'fit/{g}/{s}/{a}']['actor'],'registered checkpoint')
    check(len(rows),len(got),'unique cells')
    check(got,cells(),'complete registered grid')

def check_files(verification):
    if not verification.get('tasks') or not verification.get('proof'):raise ValueError('empty proof')
    check(set(verification['proof']),set.union(*(required_proofs(s) for s in STUDIES)),'study coverage')
    jobs={f'fit/{g}/{s}/{a}' for g,s,a,*_ in cells()}
    jobs.update('complete/'+s for s in STUDIES)
    jobs.update('publication/'+s for s in STUDIES)
    check(jobs-set(verification['tasks']),set(),'missing receipts')
    check(output_hashes(REPORT),verification['outputs'],'released asset digests')
    check(checksum(LOCAL/'r41/active.json'),verification['build'],'pinned release')
    check(checksum(OUT/'lineage.json'),verification['lineage'],'ancestry')
    for p,sha in verification['proof'].items():check(checksum(OUT/p),sha,'study evidence')
    for i,sha in verification['tasks'].items():check(checksum(keyfile(LOCAL/'receipts',i,'.json')),sha,'delivery proof')

    from .native_proof import verify_release
    verify_release(verification['tasks'])

def package(pending=None):
    verification=pending if pending is not None else read(REPORT/'verification.json')
    proof='pending' if pending is not None else checksum(REPORT/'verification.json')
    check_files(verification)
    trajectory,rows=table(REPORT/'trajectory.csv',
        'stage career seed age actor interval_seconds split metres tier n finishes rate speed progress parent_rate parent_paired_speed parent_joint historical_sha historical_rate historical_speed paired_change joint gains losses historical_parent_rate parent_actor historical_parent failed_before_first failures failure_bins'.split())
    check(len(rows),510*12,'checkpoint cells')
    verify_cells(rows,verification['checkpoints'])
    keys=set()
    for r in rows:
        if int(r['seed']) not in SEEDS or int(r['age']) not in GRID:raise ValueError('not a registered seed or age')
        if not re.fullmatch('[a-f0-9]{64}',r['actor']):raise ValueError('actor')
        if r['split'] not in ('dev','validation'):raise ValueError('panel')
        if r['paired_change'] and int(r['joint'])<20:raise ValueError('inadequate pace support')
        check(int(r['finishes'])/int(r['n']),float(r['rate']),'completion rate')
        keys.add(tuple(r[x] for x in ('career','seed','age','split','metres','tier')))
    check(len(keys),len(rows),'matched coverage')
    outputs={'trajectory.csv':trajectory}
    outputs['stability.csv']=table(REPORT/'stability.csv',('career panel metres tier source first last points peak_of_mean_age '
            'trained_loss including_parent_loss mean_of_seed_losses mean_of_seed_losses_including_parent mean_rate half_to_end_change normalized_auc drawdown final_four_sd').split())[0]
    outputs['stability-seeds.csv']=table(REPORT/'stability-seeds.csv',(
        'career panel metres tier source seed first last points parent_rate trained_loss including_parent_loss '
        'peak_age peak_including_parent_age normalized_auc trained_auc drawdown final_four_sd recovered_from_minimum half_to_end_change final_rate').split())[0]
    doc=['# Corrected race evidence','',
         'This release follows the [registered correction](../../../extras/correction/README.md). It covers 42 base careers, 27 extensions and 510 checkpoints. Three independent training seeds share each experimental condition. Matched race starts are repeated measurements of a policy.',
         '', 'The original training and original judge form the historical comparison. Development and validation changes compare it with corrected training and corrected evaluation. They cannot isolate the two effects. Frozen historical competitors are judged again on each corrected confirmation panel.',
         '', '[Matched learning curves](trajectory.csv) · [Stability](stability.csv)',
         '', 'Completion is measured over all starts. Speed columns describe finishers in metres per second. Paired speed columns are fractional changes on at least 20 joint finishes. A missing value means inadequate support or an unavailable archived comparison. Peak loss uses the best completion minus endpoint completion. Each historical or corrected curve uses its own frozen parent at decision zero. We show both losses with and without this point, on the mean curve and by [seed](stability-seeds.csv). The failure bins count the four equal distance intervals.']
    for stage in STUDIES:
        x=read(REPORT/f'{stage}-finding.json')
        selection,sel=table(REPORT/f'{stage}-selection.csv',
                 'career metres passed registered qualified ordinary qualified_ordinary hard qualified_hard'.split())
        confirmation,races=table(REPORT/f'{stage}-confirmation.csv',
                 'id metres tier n rate finishes speed progress actor component frontier allowed'.split())
        check(len(races),6*x['size'],'complete roster')
        check(len(sel),2*x['n'],'choice count')
        for r in races:
            check(int(r['n']),{'nominal':96,'ordinary':288,'hard':144}[r['tier']],'fresh stratum')
            check(int(r['finishes'])/int(r['n']),float(r['rate']),'fresh completion')
        outputs[stage+'-selection.csv']=selection
        outputs[stage+'-confirmation.csv']=confirmation
        doc+=['',f'## {stage}', '',
           f"{x['size']} frozen policies, 528 fresh starts per distance. The historical rule returned an ineligible choice for {len(x['ineligible'])} of {x['n']} career lists. The same-seed guard falls back to its own parent when no candidate passes.",
           '',f'[Confirmation]({stage}-confirmation.csv) · [Selection audit]({stage}-selection.csv)',
           '', 'Overall champion under the registered support rules — '+(', '.join(x['champions']) or 'none established')+'.']
        if stage=='Final':
            retention=', '.join(f"{24*int(n)} m {'passed' if ok else 'failed'}"
                               for n,ok in sorted(x['confirmation_retention'].items()))
            doc+=['','The validation nominee after the eligibility check was **'+x['validation_nominee']+'**.',
                 '', 'Confirmation retention · '+(retention or 'incumbent retained')+'. '+x['recommendation'],
                 '','The registered validation nominee was '+x['primary']+'. Its ordinary completion and jointly supported speed changes below use frozen Living as reference.']
            for n,q in x['principal'].items():
                a=q['ordinary']
                doc+=['',f"- {24*int(n)} m · {a['finish_change']*100:+.2f} percentage points, {percent(a['relative_speed'] if a['joint']>=20 else None)} paired speed, {a['joint']} joint finishes. Hard-condition warning {q['hard_warning']}."]
        else:
            if stage in ('II','III'):
                check(x['interactions_sha'],verification['proof']['studies/'+stage+'/interactions.json'],'interaction evidence')
                outputs[stage+'-interactions.csv'],raw=table(REPORT/(stage+'-interactions.csv'),
                    'parent width reference metres tier seed races completion completion_lo completion_hi joint speed speed_lo speed_hi'.split())
                outputs[stage+'-interaction-means.csv'],means=table(REPORT/(stage+'-interaction-means.csv'),
                    'parent width reference metres tier completion completion_seeds speed speed_seeds joint_min joint_max'.split())
                check(len(raw),72 if stage=='II' else 162,'paired interaction count')
                check(len(means)*3,len(raw),'all seeds')
                doc+=['',f'[Width × duration by seed]({stage}-interactions.csv) · [Matched means]({stage}-interaction-means.csv)',
                   '', 'The effect subtracts the reference width’s change from the wider critic’s change between 12.58M and 25.17M decisions. Completion includes all starts. Speed in m/s requires at least 20 finishes shared by all four policies per seed. The per-seed 97.5% intervals quantify scenario uncertainty only. Means require three supported seeds.',
                   '', '| Parent | Contrast | Ordinary course | Completion | Speed | Supported seeds |',
                   '|---|---|---|---:|---:|---:|']
                for r in means:
                    if r['tier']=='ordinary':
                        pace=format(float(r['speed']),'+.3f') if r['speed'] else '—'
                        doc.append(f"| {r['parent']} | {r['width']} vs {r['reference']} | {r['metres']} m | {100*float(r['completion']):+.2f} pp | {pace} | {r['speed_seeds']}/3 |")
            doc+=['','The table gives unweighted means of three matched seed differences. Completion uses percentage points. Speed uses joint finishers and requires support in all three seeds. A positive endpoint difference can reflect less deterioration. It does not establish that an athlete surpassed its frozen parent.',
                   '','| Comparison | Course | Completion | Speed | Hard completion |','|---|---:|---:|---:|---:|']
            for mode,results in sorted(x['means'].items()):
                for n,v in results.items():
                    doc+=[f"| {mode} | {int(n)*24} m | {100*v['finish']['mean']:+.2f} | {percent(v['paired_speed']['mean'])} | {100*v['hard']['mean']:+.2f} |"]
    doc+=['','A descriptive frontier entry does not establish superiority. A small cohort, shared ancestry and repeated selection limit method-level inference. The supplementary branches are separate from this release.','','Verification SHA-256 `'+proof+'`.']
    outputs['README.md']=validate('\n'.join(doc)+'\n')
    check(output_hashes(REPORT),verification['outputs'],'stable output')
    return outputs

def post(authorization):
    base=authorization['head']
    check(git('branch','--show-current'),LOCAL_BRANCH,'review branch')
    from .guard import check_access
    check_access(delivery=True)
    check(authorization['proof'],checksum(REPORT/'verification.json'),'fresh release authorization')
    check(authorization['branch'],BRANCH,'PR target')
    if not re.fullmatch(r'[a-f0-9]{40}',base):raise ValueError('invalid branch revision')
    assets=package()
    dst=EXTRAS.parent/TARGET
    ref='refs/heads/'+BRANCH
    head=git('rev-parse','HEAD')
    if head!=base:
        check(git('rev-parse','HEAD^'),base,'automatic release base')
        check(git('log','-1','--format=%s'),'Publish verified corrected matched blocks','existing release')
    remote=git('ls-remote',REMOTE,ref).split()[0]
    if remote not in (base,head):raise ValueError('remote advanced')
    if head==base:
        check(git('diff','--name-only'),'','tracked local changes')
        existing=set(git('diff','--cached','--name-only').splitlines())
        targets={TARGET+'/'+k for k in assets}
        if existing-targets:raise ValueError('unrelated staged change')
        dst.mkdir(parents=True,exist_ok=True)
        for name,text in assets.items():
            p=dst/name
            if p.is_symlink():raise ValueError('symlink not allowed')
            if p.exists():check(p.read_text(),text,'existing evidence')
            else:
                with p.open('x') as f:f.write(text)
        git('add','--',*sorted(targets))
        git('diff','--cached','--check')
        check(set(git('diff','--cached','--name-only').splitlines()),targets,'exact release file list')
        for name,text in assets.items():
            check(git('show',':'+TARGET+'/'+name),text.strip(),'staged contents')
        git('commit','--only','-m','Publish verified corrected matched blocks','--',*sorted(targets))
        head=git('rev-parse','HEAD')
    for name,text in assets.items():check(git('show',head+':'+TARGET+'/'+name),text.strip(),'review package')
    check_access(delivery=True)
    check(output_hashes(REPORT),read(REPORT/'verification.json')['outputs'],'pre-push evidence')
    check(set(git('diff','--name-only',base,head).splitlines()),{TARGET+'/'+k for k in assets},'release-only commit')
    if remote!=head:git('push',REMOTE,head+':'+ref)
    check(git('ls-remote',REMOTE,ref).split()[0],head,'published revision')
    atomic(LOCAL/'posted.json',dict(head=head,time=time.time(),files=sorted(assets)))

def maybe(report):
    a=LOCAL/'release-authority.json'
    if (LOCAL/'posted.json').exists() or not a.exists():return
    if not (REPORT/'verification.json').exists():return
    last=LOCAL/'post-failure.json'
    retries=0
    if last.exists():
        p=read(last)
        retries=p['attempts']
        if retries>=3 or time.time()-p['at']<1800:return
    try:post(read(a))
    except Exception as e:atomic(last,dict(at=time.time(),attempts=retries+1,error=str(e)[:500]))
