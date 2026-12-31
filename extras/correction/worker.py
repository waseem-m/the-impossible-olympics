"""One registered slot per worker, including pilot, audit and scoring."""
import fcntl, os, sys, traceback, json
from .ledger import Board, keyfile, atomic
from .provenance import LOCAL, OUT, check, checksum
def main():
    token,slot=sys.argv[1:]
    b=Board()
    r=b.db.execute("SELECT * FROM task WHERE status='active' AND token=?",(token,)).fetchone()
    if r is None:return
    b.bind(token,os.getpid())
    assert slot==('hpo.fit' if r['training'] else 'hpo.score')
    with keyfile(LOCAL/'logs',r['id'],'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pause=LOCAL/'yield'/token
        os.environ['V2_PAUSE']=str(pause)
        os.environ['V2_HEARTBEAT']=str(LOCAL/'beats'/token)
        try:
            if r['kind']=='audit41':
                from .checks import execute_check
                try:result=execute_check(**json.loads(r['params']))
                except Exception:
                    if not pause.exists():raise
                    traceback.print_exc()
                    result=None
            elif r['kind']=='exhibit41':
                from .viewer import consume41
                result=consume41(**json.loads(r['params']))
            elif r['kind']=='canary':
                from .canary import probe
                result=probe(slot,pause)
            elif r['kind']=='gate':
                from .release import gate
                result=gate(**json.loads(r['params']))
            else:
                from .jobs import execute
                result=execute(r['id'],r['kind'],json.loads(r['params']),pause)
            if result is None:
                if not pause.is_file():raise RuntimeError('missing durable receipt')
                b.end(token,'yield')
            else:
                active=LOCAL/'r41/active.json'
                atomic(keyfile(LOCAL/'receipts',r['id'],'.json'),dict(task=r['id'],token=token,result=result,
                       writer_build='r41',source_manifest=os.environ['R41_LAUNCH'],source_head=os.environ['R41_HEAD']))
                b.end(token,'done',checksum(keyfile(LOCAL/'receipts',r['id'],'.json')))
        except Exception:
            b.end(token,'error',traceback.format_exc())
            raise
if __name__=='__main__':
    main()
