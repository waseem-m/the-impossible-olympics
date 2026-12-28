"""Fault injections only in disposable ledgers, journals and private panels."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from . import admission as a, journal, cost, guard, contracts as c, evidence, qualification, graph
from .inventory import read
from .ledger import Board,atomic
from .provenance import compatibility, digest, checksum
from critic_study import route
from finish_line import data

class Safeguards(TestCase):
    def test_slots_and_deferred_cost(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            b=Board(root)
            a.install(b)
            b.add('decision','depth',0,{})
            self.assertFalse(b.claim('decision'))
            for i in range(8):b.add(str(i),'audit41',1,{})
            def request(i):
                x=Board(root)
                try:return x.claim(str(i))
                finally:x.db.close()
            with ThreadPoolExecutor(4) as pool:
                hits=list(filter(bool,pool.map(request,range(8))))
            self.assertEqual(len(hits),2)
            b.add('late','audit41',1,{})
            self.assertIsNone(b.claim('late'))
            self.assertEqual(len(b.eligible(10,1)),0)
            b.end(hits[0],'yield')
            self.assertTrue(b.claim('late'))
            b.db.close()
            b=Board(root)
            a.install(b)
            self.assertEqual(len(b.eligible(10,1)),0)
            self.assertEqual(b.db.execute('select count(*) from attempt').fetchone()[0],3)
            with patch.object(cost,'decision_cost',return_value='verified'):
                a.sync_cost(b)
            self.assertTrue(b.claim('decision'))
            b.db.close()

    def test_matrix_pin_survives_absence_replacement_and_restart(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            b=Board(root)
            a.install(b)
            a.change(b,'science','ok')
            b.add('seal/III','seal',1,dict(stage='III'))
            with patch.object(a,'matrix_ready',side_effect=['A',None,'B','B','A']):
                self.assertEqual(a.sync_matrix(b),'A')
                for _ in range(3):
                    b.db.close()
                    b=Board(root)
                    a.install(b)
                    with self.assertRaises(ValueError):a.sync_matrix(b)
                    self.assertIsNone(b.claim('seal/III'))
                self.assertEqual(a.sync_matrix(b),'A')
                self.assertTrue(b.claim('seal/III'))
            b.db.close()

    def test_mismatched_age_log_job_and_earlier_span(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            atomic(root/'job.json',{'seed':41})
            job=digest(read(root/'job.json'))
            def commit(i):
                journal.commit(root,f'state-rolling-{i%2}',i,job,lambda f:f.write(bytes([i])),
                               [dict(age=i,optimizer_seconds=1)],i-1,0,clock=lambda:4)
            for i in range(1,4):commit(i)
            side=read(root/'state-rolling-1.json')
            log=root/'updates.jsonl'
            clean=log.read_bytes()
            self.assertEqual(cost.interval(root,3),(0,12))
            with self.assertRaises(ValueError):journal.verify(root,side,'wrong')
            log.write_bytes(clean.replace(b'": 1}',b'": 999}',1))
            with self.assertRaises(ValueError):journal.verify(root,side,job)
            with self.assertRaises(ValueError):commit(4)
            log.write_bytes(clean)
            span=root/'segments/1.json'
            atomic(span,dict(read(span),seconds=9999))
            with self.assertRaises(ValueError):cost.interval(root,3)
            with self.assertRaises(ValueError):
                journal.verify(root,dict(age=4,semantics=compatibility()['legacy'],sha='old'),job,1)

    def test_all_seeds_swapped(self):
        q={f'{g}/{s}':c.pick(sorted(graph.age_id(g,s,a) for a in c.FIRST),g.split('-')[0],
                              lambda i:(True,0)) for g,s in product(c.ORIGINAL,c.SEEDS)}
        evidence.ownership('Final',dict(choices=q))
        i,j=list(q)[:2]
        q[i],q[j]=q[j],q[i]
        with self.assertRaisesRegex(ValueError,'seed'):evidence.ownership('Final',dict(choices=q))

    def test_borderline_support_and_same_seed_inheritance(self):
        # Equal time and one loss among 20. Only joint-support eligibility changes.
        seed=c.SEEDS[1]
        def field(n,good):
            return [dict(distance=24*n,key=j,layout=[],start='same',physics={},finish=j<good,
                         tier='ordinary',time=6*n) for j in range(20)]
        def rows(root,split,n,i):
            return field(n,20 if i in c.ARMS or i==winner or n==1 else 19)
        winner=c.label('Fast',128,seed,c.FIRST[0])
        stats={n:{t:dict(rate=1.,pace=4.) for t in data.TIERS} for n in (1,2)}
        from collections import defaultdict
        plans=[]
        with patch.object(route,'rows',rows):
            for stage in ('I','II','III'):
                plan=c.width_selection(stage,defaultdict(lambda:stats),Path('.'))
                plans.append(plan)
                evidence.ownership(stage,plan)
                self.assertEqual(list(filter(bool,plan['deployment'].values())),[winner])
                self.assertIsNone(plan['deployment']['Fast-64'])
                for s in c.SEEDS:
                    item=plan['choices'][f'Fast-128-{s}']
                    self.assertEqual(item['eligible'],s==seed)
                    self.assertEqual(item['passed'],[winner] if s==seed else [])
                    self.assertEqual(item['qualified'],winner if s==seed else 'Fast')
                    self.assertEqual(item['fallback'],None if s==seed else 'Fast')
            evidence.attached(plans[1]['choices'],plans[2]['choices'])

    def test_bonus_alias_principal_no_standard(self):
        ids=[f'Fast-B-speed{bonus}-gae0.995-kl0-209101-4096' for bonus in (0.25,0.5)]
        r=dict(seed=209101,age=4096,base_id='Fast',arm='B',parent={})
        with patch('correction.inventory.valid_source'),patch.object(data,'identity',return_value='same'):
            aliases=qualification.equivalent_bonuses(reversed(ids),lambda i:r)
        fields=dict(primary=ids[1],qualified_primary=ids[1],allowed=ids)
        qualification.canonical(fields,aliases)
        self.assertEqual(fields,dict(primary=ids[0],qualified_primary=ids[0],allowed=[ids[0]],aliases={ids[1]:ids[0]}))
