"""Operational handoff for the registered study. Spring never gates critic admission."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context, set_forkserver_preload
from threading import Lock
import time
import traceback

from finish_line import spring
from finish_line.pool import Dispatch, LIMIT, safe, tick
from tier1.common import read, save, sha, stamp
from . import campaign
from .core import OLD, LOCAL, CLOSE, TRAIN_STOP, register, root

SPRING = 6
FINAL_LOCAL = OLD.parents[4]/'rl-final-local'


def blocked(old, gate):
    done = old/'complete.json'
    if not done.is_file():
        return 'waiting for final campaign completion'
    if not (old/'verdict.json').exists() or sha(old/'verdict.json') != read(done)['verdict']:
        return 'waiting for verified predecessor completion'
    if not gate.finished.exists():
        return 'waiting for previous owner release'
    return None


class Share:
    """One atomic demand for two independent queues and the generic backfill."""
    def __init__(self, owner):
        self.owner = owner
        self.lock = Lock()
        self.counts = {'critic':0, 'spring':0}

    def reserve(self, key, n):
        with self.lock:
            total = sum(self.counts.values()) - self.counts[key] + n
            assert 0 <= n <= total <= LIMIT
            if self.counts[key] != n:
                self.owner.claim(total)
                self.counts[key] = n


class Queue(Dispatch):
    def __init__(self, share, key, out, local, slots):
        super().__init__(out, local)
        self.gate = share.owner
        self.share, self.key, self.limit = share, key, slots

    def reserve(self, n):
        self.share.reserve(self.key,n)

    def __enter__(self):
        # Separate executors keep Spring process failures out of critic workers.
        self.executor = ProcessPoolExecutor(max_workers=SPRING if self.key=='spring' else LIMIT,
                                            mp_context=get_context('forkserver'))
        return self

    def __exit__(self, *args):
        self.executor.shutdown(wait=True,cancel_futures=True)
        self.reserve(0)


def optional(old, d, main):
    folder = old/'spring'
    marker = folder/'recovery-status.json'
    try:
        with d:
            spring.secondary(old,d)
        if not (folder/'exploratory.json').is_file():
            raise RuntimeError('Spring ended without a paired report. Inspect quarantine.')
        result = dict(status='complete',report=sha(folder/'exploratory.json'))
    except Exception:
        result = dict(status='unresolved',trace=traceback.format_exc())
    finally:
        main.limit = LIMIT
    print('Spring recovery', result, flush=True)
    save(marker,dict(at=stamp(),**result),replace=True)


def execute(out, owner):
    share = Share(owner)
    folder = OLD/'spring'
    recover = ((folder/'gate.json').is_file() and not (folder/'exploratory.json').exists()
               and not (folder/'recovery-status.json').exists() and time.time()<TRAIN_STOP)
    with ThreadPoolExecutor(max_workers=1) as helper:
        with Queue(share,'critic',out,LOCAL,LIMIT-SPRING if recover else LIMIT) as main:
            if recover:
                side = Queue(share,'spring',OLD,FINAL_LOCAL,SPRING)
                helper.submit(optional,OLD,side,main)
            campaign.schedule(out,main)


def main():
    out = root()
    if (out/'complete.json').exists():
        return
    register(out)
    owner = campaign.gate()
    last = None
    while time.time()<CLOSE:
        tick()
        reason = blocked(OLD,owner)
        if not reason and safe(out,LIMIT):
            break
        reason = reason or 'waiting for safe resources'
        if reason != last:
            campaign.status(reason)
            last = reason
        time.sleep(15)
    else:
        return
    if time.time()>=TRAIN_STOP and not (out/'confirmation-lock.json').exists():
        return
    set_forkserver_preload(['critic_study.campaign','finish_line.spring'])
    owner.begin()
    try:
        campaign.status('verified predecessor, independent Spring and critic queues',
                        predecessor=sha(OLD/'complete.json'), protocol=sha(out/'protocol.json'),
                        service=sha(__file__),spring=sha(spring.__file__))
        execute(out, owner)
    finally:
        owner.release()
    save(out/'complete.json',dict(at=stamp(),verdict=sha(out/'verdict.json')))
    campaign.status('finished',verdict=sha(out/'verdict.json'))


if __name__ == '__main__':
    main()
