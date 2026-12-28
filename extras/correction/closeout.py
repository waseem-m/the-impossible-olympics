"""Bounded end-of-campaign posting. Only release a small, verified, non-raw report."""
import csv, io, json, math, os, re, subprocess, time
from pathlib import Path
from .provenance import OUT, LOCAL, EXTRAS, check, checksum
from .ledger import atomic,keyfile
from .inventory import read
from .contracts import STUDIES,SEEDS,START,END,GRID

BRANCH='research/scientific-correction-v2'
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

def package():
    verification=read(REPORT/'verification.json')
    proof=checksum(REPORT/'verification.json')
    check(checksum(OUT/'lineage.json'),verification['lineage'],'ancestry')
    for p,sha in verification['proof'].items():check(checksum(OUT/p),sha,'study evidence')
    for i,sha in verification['tasks'].items():check(checksum(keyfile(LOCAL/'receipts',i,'.json')),sha,'delivery proof')
    trajectory,rows=table(REPORT/'trajectory.csv',
        'stage career seed age actor interval_seconds split metres tier n finishes rate speed progress parent_rate parent_paired_speed parent_joint historical_sha historical_rate historical_speed paired_change joint gains losses'.split())
    check(len(rows),510*12,'checkpoint cells')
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
            'peak_of_mean_loss mean_of_seed_losses mean_rate half_to_end_change').split())[0]
    doc=['# Corrected race evidence','',
         'This release follows the [registered correction](../../../extras/correction/README.md). It covers 42 base careers, 27 extensions and 510 checkpoints. Three independent training seeds share each experimental condition. Matched race starts are repeated measurements of a policy.',
         '', 'The original training and original judge form the historical comparison. Development and validation changes compare it with corrected training and corrected evaluation. They cannot isolate the two effects. Frozen historical competitors are judged again on each corrected confirmation panel.',
         '', '[Matched learning curves](trajectory.csv) · [Stability](stability.csv)',
         '', 'Completion is measured over all starts. Speed columns describe finishers in metres per second. Paired speed columns are fractional changes on at least 20 joint finishes. A missing value means inadequate support or an unavailable archived comparison. Peak loss is reported both from the mean curve and as an average of individual losses.']
    for stage in STUDIES:
        x=read(REPORT/f'{stage}-finding.json')
        selection,sel=table(REPORT/f'{stage}-selection.csv',
                 'career metres passed registered qualified ordinary qualified_ordinary hard qualified_hard'.split())
        confirmation,races=table(REPORT/f'{stage}-confirmation.csv',
                 'id metres tier n rate finishes speed progress actor component frontier'.split())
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
            doc+=['','The registered validation nominee was '+x['primary']+'. Its ordinary completion and jointly supported speed changes below use frozen Living as reference.']
            for n,q in x['principal'].items():
                a=q['ordinary']
                doc+=['',f"- {24*int(n)} m · {a['finish_change']*100:+.2f} percentage points, {percent(a['relative_speed'] if a['joint']>=20 else None)} paired speed, {a['joint']} joint finishes. Hard-condition warning {q['hard_warning']}."]
        else:
            doc+=['','The table gives unweighted means of three matched seed differences. Completion uses percentage points. Speed uses joint finishers and requires support in all three seeds. A positive endpoint difference can reflect less deterioration. It does not establish that an athlete surpassed its frozen parent.',
                   '','| Comparison | Course | Completion | Speed | Hard completion |','|---|---:|---:|---:|---:|']
            for mode,results in sorted(x['means'].items()):
                for n,v in results.items():
                    doc+=[f"| {mode} | {int(n)*24} m | {100*v['finish']['mean']:+.2f} | {percent(v['paired_speed']['mean'])} | {100*v['hard']['mean']:+.2f} |"]
    doc+=['','A descriptive frontier entry does not establish superiority. A small cohort, shared ancestry and repeated selection limit method-level inference. The supplementary branches are separate from this release.','','Verification SHA-256 `'+proof+'`.']
    outputs['README.md']=validate('\n'.join(doc)+'\n')
    return outputs

def post(authorization):
    base=authorization['head']
    check(git('branch','--show-current'),BRANCH,'review branch')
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
