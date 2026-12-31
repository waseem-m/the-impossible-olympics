from pathlib import Path
import subprocess,sys,os,time,random,tempfile,unittest
from correction.ledger import Board,allocate,allowed,atomic,generation
from correction.provenance import EXTRAS, checksum

class Sharing(unittest.TestCase):
    def test_live_process_visibility_through_yield(self):
        # Fixture uses the exact unchanged coordinator, private lock and process list.
        from critic_matrix.dispatch import Gate
        for f in ('fixed_race/worker_capacity.py','critic_matrix/dispatch.py','finish_line/lease.py'):
            self.assertEqual(checksum(EXTRAS/f),checksum(EXTRAS.parents[1]/'rl-matrix/extras'/f))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            g=Gate(root)
            g.generic_cgroup.write_text(d)
            g.finished.touch()
            g.begin()
            children=[]
            try:
                for slot in ('hpo.fit','hpo.score'):
                    p=subprocess.Popen(['/bin/sh','-c','read a; exec "$@"','wrapper',sys.executable,
                        '-c','import sys;print("ready",flush=True);input();print("yield",flush=True);input()',slot],
                        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
                    children.append(p)
                    (root/'cgroup.procs').write_text(' '.join(str(c.pid) for c in children))
                    self.assertEqual(g.workers(),len(children))
                    print('exec',file=p.stdin,flush=True)
                    self.assertEqual(p.stdout.readline().strip(),'ready')
                    self.assertEqual(g.workers(),len(children))
                for demand in (0,6,19,21,7,21):
                    self.assertEqual(g.available(demand),min(demand,19))
                for j,p in enumerate(children):
                    print('yield',file=p.stdin,flush=True)
                    self.assertEqual(p.stdout.readline().strip(),'yield')
                    self.assertEqual(g.available(21),19+j)
                    if j:p.kill()
                    else:print('exit',file=p.stdin,flush=True)
                    p.wait(timeout=3)
                    self.assertEqual(g.available(21),20+j)
            finally:
                for p in children:
                    if p.poll() is None:p.kill()
                    p.wait();p.stdin.close();p.stdout.close()
                g.release()
            self.assertTrue(g.finished.exists())
            self.assertEqual(allocate(0,0,0,0,0,0)[2],21)

    def test_priority_and_storage(self):
        self.assertEqual(allocate(6,4,20,0,0,0),(4,11,0,15))
        self.assertEqual(allocate(6,0,20,15,0,0),(0,15,0,0))
        self.assertEqual(allocate(0,0,6,0,0,0),(0,6,15,21))
        rand=random.Random(42)
        for _ in range(2000):
            u,v,n,g,p,c=[rand.randrange(22) for _ in range(6)]
            pv,pc,pg,free=allocate(u,v,n,g,p,c)
            self.assertLessEqual(u+pv+pc+pg,21)
            self.assertEqual(free,max(0,21-u-p-c-g))
        G=2**30
        self.assertTrue(allowed(35*G,60*G,0,8))
        self.assertFalse(allowed(35*G,60*G,0,8,(5*G,0)))
        self.assertFalse(allowed(25*G,60*G,0))
        self.assertFalse(allowed(50*G,21*G,0))

    def test_recovery_ownership_and_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=Board(root); b=Board(root)
            a.add('parent','test',1,{})
            a.add('child','test',1,{},['parent'])
            self.assertIsNone(a.claim('child'))
            t=a.claim('parent')
            self.assertIsNone(b.claim('parent'))
            a.bind(t,os.getpid());b.reconcile()
            self.assertIsNone(b.claim('parent'))
            b.db.execute("UPDATE task SET birth='old' WHERE id='parent'")
            b.reconcile()
            t2=b.claim('parent')
            a.end(t,'done')
            self.assertIsNone(a.claim('child'))
            b.end(t2,'yield')
            a.end(a.claim('parent'),'done')
            self.assertIsNone(a.claim('parent'))
            for _ in range(3):a.end(a.claim('child'),'error')
            self.assertFalse(a.eligible(21))
            self.assertEqual(a.db.execute("SELECT status FROM task WHERE id='child'").fetchone()[0],'blocked')
