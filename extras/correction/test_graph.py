import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import graph,contracts as spec
from .ledger import Board
from .provenance import digest

def fake(stage,n):
    ids=[f'member{i}' for i in range(n)]
    seal=dict(records=dict.fromkeys(ids,{}),identities=dict.fromkeys(ids,'id'),
              keys=[spec.race_keys(stage,b) for b in range(3)])
    proof=dict(study=stage,seal=digest(seal),
        receipts={f'{i}/{n}/{b}':'verified' for i in ids for n in (1,2) for b in range(3)})
    return seal,proof

class Handoff(unittest.TestCase):
    @patch.object(graph,'validate_previous',spec.validate_shape)
    def test_admission_and_execution(self):
        for extend in [[],['Fast',128],['Living2',128],['Mix2',128],['Mix2',256]]:
            with self.subTest(extend=extend),TemporaryDirectory() as tmp:
                b=Board(Path(tmp))
                with b.transaction():
                    b.add('parents','parents',1,{})
                    graph.register_grid(b,'Final')
                    b.add('seal/Final','seal',1,{},['measure/'+graph.age_id(c,s,a)
                          for c in spec.ORIGINAL for s in spec.SEEDS for a in spec.FIRST])
                done=[];tasks=set();runs={}
                while True:
                    records=b.eligible(1000,now=1)
                    if not records:break
                    for row in records:
                        i=row['id']
                        if row['kind'] not in ('seal','complete','depth'):
                            b.db.execute("UPDATE task SET status='done' WHERE id=?",(i,))
                            if row['kind']=='fit':
                                k=i.rsplit('/',1)[0]
                                runs.setdefault(k,[]).append(int(i.rsplit('/',1)[1]))
                            continue
                        token=b.claim(i)
                        self.assertIsNotNone(token)
                        if i=='decide/I':
                            with b.transaction():graph.admit_depth(b,extend)
                        else:
                            stage=i.split('/')[1]
                            seal,proof=fake(stage,3+len(done))
                            with b.transaction():
                                if i.startswith('seal/'):
                                    graph.confirmation(b,stage,seal)
                                else:
                                    if stage=='I' and extend:
                                        self.assertEqual(len([v for v in runs.values() if len(v)==15]),6)
                                    graph.register_child(b,stage,seal,proof,extend)
                                    done.append(stage)
                        b.end(token,'done','proof')
                self.assertEqual(done,list(spec.STUDIES))
                self.assertEqual(b.db.execute("SELECT count(*) FROM task WHERE status!='done'").fetchone()[0],0)
                self.assertEqual(len(runs),42)
                self.assertEqual(sum(len(v) for v in runs.values()),510)
                self.assertEqual(sum(tuple(v)==spec.GRID for v in runs.values()),27)
                self.assertTrue(all(tuple(v) in (spec.FIRST,spec.GRID) for v in runs.values()))
                b.db.close()

    def test_missing_evidence_rejected(self):
        a,b=fake('I',5)
        b['receipts'].popitem()
        with self.assertRaises(ValueError):spec.validate_previous('I',a,b)

    def test_fallback(self):
        for stage in ('I','II','III'):
            grade=lambda p,i:(False,(int(i.split('-')[-1]),))
            q=spec.width_selection(stage,{},None,quality=grade)
            for k,m in q['choices'].items():
                self.assertFalse(m['eligible'])
                self.assertEqual(m['qualified'],k.split('-')[0])
                self.assertEqual(m['candidates'],7 if stage=='I' else 15)
            for group in q['methods'].values():
                for pair in group:
                    for role in ('treatment','control'):
                        if pair[role]!=pair['parent']:self.assertIn(str(pair['seed']),pair[role])
        with self.assertRaises(ValueError):spec.pick(['a'],'parent',lambda i:(False,0),'other seed')
        self.assertEqual(spec.pick(['a','b'],'parent',lambda i:(i=='b',1))['qualified'],'b')
        for metric in (.7,.9):
            table={k:{n:{t:dict(rate=v,pace=4.) for t in ('ordinary','nominal','hard')} for n in (1,2)}
                   for k,v in [('Living',.9),('learner',metric)]}
            self.assertEqual(spec.final_quality(table,'learner')[0],metric>.8)

    def test_panel_disjointness(self):
        from critic_study import core
        from critic_depth import design as d
        from critic_matrix import design as m
        from finish_line import data
        used={x['key']+extra for fn in (core.cases,d.cases,m.cases) for t in core.STAGES for x in fn(t,1)
              for extra in (0,15000000)}
        used.update(q['key']+extra for t in ('test0','test1','test2','dev','validation')
                    for q in data.panel(t,1) for extra in (0,15000000))
        for study in spec.STUDIES:
            for t in core.STAGES:
                a=spec.cases(study,t,1);b=spec.cases(study,t,2)
                self.assertEqual([x['key'] for x in a],[x['key'] for x in b])
                self.assertEqual([sum(x['tier']==tier for x in a) for tier in data.TIERS],[32,96,48])
                for x in b:
                    for extra in (0,15000000):
                        key=x['key']+extra
                        self.assertNotIn(key,used)
                        self.assertLess(key,2**31)
                        used.add(key)
