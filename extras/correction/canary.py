from pathlib import Path
import os,time,json
from .provenance import LOCAL
def probe(slot,pause):
    # Observe the unchanged counting algorithm directly. No claims, grants or writes upstream.
    from critic_matrix.dispatch import Gate
    root=LOCAL.parent/'rl-distill-hpo-local/capacity'
    gate=object.__new__(Gate)
    gate.generic_cgroup=root/'generic-cgroup'
    group=Path(gate.generic_cgroup.read_text().strip())
    records=[]
    for _ in range(3):
        assert str(os.getpid()) in (group/'cgroup.procs').read_text().split()
        assert slot.encode() in Path('/proc/self/cmdline').read_bytes().split(b'\0')
        count=gate.workers()
        assert 1<=count<=21
        records.append(dict(time=time.time(),pid=os.getpid(),count=count,slot=slot))
        time.sleep(.3)
    return records
