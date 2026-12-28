"""Regression tests for promotion, archival bindings and stage admission."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from . import contracts as c, qualification as q, evidence
from .inventory import read,F
from .test_graph import fake
from finish_line import data,confirm,selection
from fixed_race.report import metric

class Integrity(TestCase):
    def test_failure_cannot_become_a_champion(self):
        def field(a,b):
            return {k:{n:[dict(tier=t,key=j,layout=[],start='same',physics={},distance=24*n,
                                finish=j<win,time=6*n,metres=24*n if j<win else 12*n,failure='fall')
                           for t in data.TIERS for j in range(96)] for n in (1,2)}
                    for k,win in [('Living',a),('B',b)]}
        def scores(z):
            return {k:{n:{t:metric(selection.split(r,t)) for t in data.TIERS} for n,r in v.items()} for k,v in z.items()}
        val=scores(field(96,48))
        choice=c.pick(['B'],'Living',lambda i:c.final_quality(val,i))
        self.assertFalse(choice['eligible'])
        for v in ('academy','clinic:foo'):
            self.assertIsNone(next(iter(q.families({'B':dict(view=v)},val).values()))['deployment'])
        fresh=field(48,96)
        roster={'Living':{},'B':dict(base_id='Living')}
        seal=dict(names=list(roster),historical=['Living'],primary='B',methods=[])
        for qualified in (False,True):
            if qualified:seal.update(allowed=[],qualified_primary=choice['qualified'])
            with TemporaryDirectory() as td:
                confirm.assess(Path(td),roster,seal,scores(fresh),fresh)
                v=read(Path(td)/'verdict.json')
                r=v['claims']['B']
                self.assertEqual(r['overall'],not qualified)
                self.assertEqual(bool(r['parent_gain']),not qualified)
                self.assertEqual(bool(r['adjusted_wins']),not qualified)
                self.assertIsNotNone(v['principal'])
                if qualified:
                    self.assertIsNone(v['qualified_principal'])
                    self.assertEqual(v['deployed'],'Living')
    def test_family_and_seed_boundaries(self):
        for name in ('I','II','III'):
            unique=c.label('Fast',128,c.SEEDS[1],c.START)
            for target in [unique,None]:
                plan=c.width_selection(name,{},None,quality=lambda p,i:(i==target,0))
                self.assertEqual(plan['deployment']['Fast-128'],target)
                self.assertEqual(plan['deployment']['Fast-64'],None)
                for k,v in plan['methods'].items():
                    self.assertEqual([r['seed'] for r in v],list(c.SEEDS))
                    if k.endswith('eligible'):
                        for r in v:
                            if r['seed']!=c.SEEDS[1]:
                                self.assertEqual(r['treatment'],r['parent'])
    def test_binding(self):
        r=read(F/'shortlist.json')['records']
        roles=q.archive_roles(r)
        self.assertEqual(Counter(roles.values()),dict(Living=154,Wide=252,Geometry=51))
        for i,k in q.EXPECTED.items():
            bound=q.bind(i,r[i],k,r,r[k])
            self.assertEqual(confirm.parent_of(i,bound),k)
            with self.assertRaises(ValueError):q.bind(i,r[i],k,r,dict(r[k],view='wrong'))
    def test_missing_evidence(self):
        seal,proof=fake('II',1)
        with self.assertRaises(ValueError):c.validate_previous('II',seal,proof)
        choices={f'{p}-{w}-{s}':{'eligible':False} for p,w,s in c.RUNS}
        evidence.attached(choices,choices)
        with self.assertRaises(ValueError):evidence.attached(choices,dict(choices,**{next(iter(choices)):None}))
        with self.assertRaises(ValueError):evidence.attached({},choices)
        # A forged second mapping cannot count as a second entrant.
        lock=dict(study='I',records={},keys=[c.race_keys('I',b) for b in range(3)])
        ref=read(F/'shortlist.json')['records']['Fast']
        lock['records']={'A':ref,'B':ref}
        lock['identities']={i:data.identity(v) for i,v in lock['records'].items()}
        with self.assertRaisesRegex(ValueError,'one evaluation per policy'):
            evidence.design('I',lock,{},[])
    def test_alias_requires_exact_identity_and_seed(self):
        rows=read(F/'shortlist.json')['records']
        canonical=c.label('Fast',64,c.SEEDS[0],c.START)
        alt=canonical.replace('speed0.1-','speed0.5-')
        record=dict(rows[canonical],arm='B',base_id='Fast',parent=rows['Fast'])
        pair={canonical:record,alt:dict(record)}
        self.assertEqual(q.equivalent_bonuses(pair,pair.get),{alt:canonical})
        pair[alt]=dict(record,view='different')
        self.assertEqual(q.equivalent_bonuses(pair,pair.get),{})
        pair[alt]=dict(record,seed=0)
        with self.assertRaises(ValueError):q.equivalent_bonuses(pair,pair.get)

    def test_locked_hash_change(self):
        from . import studies
        from .ledger import atomic
        from .provenance import checksum
        from unittest.mock import patch
        with TemporaryDirectory() as tmp,patch.object(studies,'OUT',Path(tmp)):
            root=studies.work('Final')
            hashes={}
            for name in ('protocol','selection','extension'):
                path=root/(name+'.json')
                atomic(path,{})
                hashes[name]=checksum(path)
            atomic(root/'confirmation-lock.json',dict(records={},identities={},**hashes))
            studies.sealed('Final')
            atomic(root/'selection.json',{'changed':True})
            with self.assertRaises(ValueError):studies.sealed('Final')
