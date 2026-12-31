"""Registered Access careers, immutable policy receipts and bank-specific recovery."""
from .inventory import O, ACCESS, read, prior_run, valid_source
from .provenance import OUT, LOCAL, check, digest, checksum
from .ledger import keyfile

def registration(study):
    if study not in ACCESS:raise ValueError('unknown Access study')
    path=O/('overnight-'+study)/'registration.json'
    expected=read(OUT/'lineage.json')['access'][study]
    check(checksum(path),expected['registration'],'Access registration')
    data=read(path)
    check(data['ages'],expected['ages'],'Access age grid')
    return data

def config(data):
    if 'banks' in data:
        return [(tag,dict(parent=data['parent'],seed=s,arm='mixed')) for tag in data['banks'] for s in data['seeds']]
    return [('donor',job) for job in data['jobs']]

def binding(study,tag,meta,spec,ages):
    return digest(['access-v2',study,tag,meta,spec,ages])

def point(folder,spec,age):
    check(folder.name,f"{spec['seed']}-{spec['arm']}",'Access owner')
    check(read(folder/'origin.json'),spec,'Access origin')
    directory=folder/f'age-{age:04}'
    complete=directory/'complete.json'
    record=read(complete)
    check(record['age'],age,'Access policy age')
    sha=checksum(directory/'policy.pt')
    check(sha,record['checkpoint'],'Access policy checkpoint')
    return dict(age=age,checkpoint=sha,completion=checksum(complete))

def owner(study,v):
    """Resolve only from the registration. Whole controls deliberately reuse the donor run."""
    label=v['label']
    target='hurdle-access-v4' if study=='self-starts' and label.endswith('-whole') else study
    data=registration(target)
    age=v['age']
    if type(age) is not int or age not in data['ages']:raise ValueError('unregistered Access age')
    matches=[]
    for index,(tag,spec) in enumerate(config(data)):
        name=f"{spec['seed']}-{spec['arm']}"
        key=name if tag=='donor' else f"{spec['seed']}-{tag}"
        if key!=label:continue
        if target!=study and spec['arm']!='whole':continue
        rel=f'access/{target}/{tag}/{name}'
        check((v['source'],v['relative']),(spec['parent'],f'{rel}/age-{age:04}/policy.pt'),'Access participant')
        matches.append((f'access/{target}/{index}',prior_run(rel),spec))
    check(len(matches),1,'unique Access registration')
    return matches[0]

def checkpoint(group,v):
    if v['age'] is None:
        path=valid_source(v['source'])
        return path,v['source']['checksum']
    job,folder,spec=owner(group['study'],v)
    age=v['age']
    record=point(folder,spec,age)
    # A copied policy *and* matching complete.json must not replace a registered age.
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect((LOCAL/'work.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("SELECT token,receipt FROM task WHERE id=? AND status='done'",(job,)).fetchone()
    if not row:raise ValueError('missing completed Access task '+job)
    receipt=keyfile(LOCAL/'receipts',job,'.json')
    check(checksum(receipt),row[1],'Access training receipt')
    saved=read(receipt)
    check((saved['task'],saved['token'],saved['result']['folder']),(job,row[0],str(folder)),'Access training owner')
    check(checksum(folder/'access-source.json'),saved['result']['source'],'Access bank identity')
    check(saved['result']['points'][str(age)],record,'original Access completion')
    return folder/f'age-{age:04}/policy.pt',record['checkpoint']
