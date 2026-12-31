"""Only the generic service has a new drop-in. No changes to the matrix owner's files."""
from pathlib import Path
import os, sys, time, signal, subprocess, fcntl, json
from .provenance import LOCAL, EXTRAS, checksum
from .ledger import atomic, generation

HOME=LOCAL.parent
CAP=HOME/'rl-distill-hpo-local/capacity'
UNIT='impossible-olympics-hpo.service'
FILE=Path.home()/'.config/systemd/user'/(UNIT+'.d')/'zzz-correction-v2.conf'
def ctl(*args):
    return subprocess.check_output(['systemctl','--user',*args],text=True,timeout=45).strip()

def drain(pid):
    # Hold only generic admissions. The independent matrix can increase demand
    # throughout this drain. Signal the dispatcher alone, never a worker.
    g=Path((CAP/'generic-cgroup').read_text().strip())
    assert g.name==UNIT and generation(pid)
    identity=generation(pid)
    def parent():
        return generation(pid)==identity and str(pid) in (g/'cgroup.procs').read_text().split()
    assert parent()
    with (CAP/'lock').open('r') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        assert parent()
        os.kill(pid,signal.SIGSTOP)
    try:
        end=time.monotonic()+150
        requested={}
        while parent() and time.monotonic()<end:
            children=[i for i in (g/'cgroup.procs').read_text().split() if int(i)!=pid]
            if not children:
                # Check every requested recovery inside the generic archive.
                for marker,folder in requested.items():
                    progress=json.loads((folder/'progress.json').read_text())
                    assert any(json.loads(meta.read_text())['age']==progress['age']
                               and checksum(meta.with_suffix('.pt'))==json.loads(meta.read_text())['sha']
                               for meta in folder.glob('state-*.json') if meta.with_suffix('.pt').is_file())
                atomic(LOCAL/'handoff.json',dict(time=time.time(),pid=pid,generic_tasks=list(requested)))
                # No worker left in cgroup. SIGTERM is pending on the stopped dispatcher.
                ctl('stop','--no-block',UNIT)
                for _ in range(100):
                    if not parent() or ctl('show','-p','ActiveState','--value',UNIT)!='active':break
                    time.sleep(.02)
                return
            for child in children:
                try: args=Path('/proc',child,'cmdline').read_bytes().decode().strip('\0').split('\0')
                except (FileNotFoundError,ProcessLookupError):continue
                if 'hpo.fit' in args and '-m' in args and args[args.index('-m')+1]=='hpo.fit':
                    marker=Path(args[-1])
                    assert marker.parent==CAP/'yield'
                    folder=Path(args[args.index('hpo.fit')+1])
                    requested[marker.name]=folder
                    marker.touch()
            time.sleep(.25)
        raise RuntimeError('Drain timed out, leaving original scheduling intact')
    finally:
        if parent():os.kill(pid,signal.SIGCONT)
def main(rollback=False):
    pid=int(ctl('show','-p','MainPID','--value',UNIT))
    assert pid>1 and FILE.exists()==rollback
    if rollback:(LOCAL/'hold').touch()
    drain(pid)
    for _ in range(100):
        if ctl('show','-p','MainPID','--value',UNIT)=='0':break
        time.sleep(.2)
    assert ctl('show','-p','MainPID','--value',UNIT)=='0'
    new='[Service]\nExecStart=\nExecStart='+str(HOME/'rl-hpo/extras/run')+' '+str(EXTRAS/'correction/backfill.py')+' --local '+str(HOME/'rl-hpo-local')+' --workers 21\n'
    try:
        if rollback:FILE.rename(LOCAL/'rollback.conf')
        else:FILE.write_text(new)
        ctl('daemon-reload')
        ctl('start',UNIT)
        if not rollback:
            for _ in range(35):
                time.sleep(1)
                if (LOCAL/'grant.json').exists() and json.loads((LOCAL/'grant.json').read_text())['pid']==int(ctl('show','-p','MainPID','--value',UNIT)):return
            raise RuntimeError('Check coordinator health')
    except BaseException:
        if not rollback and FILE.exists() and FILE.read_text()==new:
            FILE.rename(LOCAL/'failed.conf')
            ctl('daemon-reload')
        ctl('start',UNIT)
        raise
if __name__=='__main__':main('--rollback' in sys.argv)
