"""Create the reviewed, one-way producer list offline, never from a worker."""
import json,subprocess
from .provenance import OUT, sources, digest, EXTRAS, check
from hashlib import sha256
def main():
    record=json.loads((OUT/'protocol.json').read_bytes())
    base='450a37f4584c438226402b72e8a3ca14c8f69bef'
    check(record['revision'],base,'original revision')
    for f,v in record['sources'].items():
        check(sha256(subprocess.check_output(['git','show',f'{base}:extras/{f}'],cwd=EXTRAS)).hexdigest(),v,f)
    new=sources()
    changes={f for f,v in record['sources'].items() if new.get(f)!=v}
    check(changes,{'correction/provenance.py','hpo/fit.py','tier1/refinement.py','correction/continuity.py',
                   'overnight/hurdle_access.py','overnight/academy_access.py'},'reviewed changes')
    old=json.loads(subprocess.check_output(['git','show','363c11a5aa6a76124bdde4303813c9ff1f27871c:extras/correction/compatibility.json'],cwd=EXTRAS))['consumer']
    cert=dict(r41=old,legacy=record['semantics'],producer=record['sources'],revision=base,consumer=new,
              registration=digest(record),changes=sorted(changes))
    (EXTRAS/'correction/compatibility.json').write_text(json.dumps(cert,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
