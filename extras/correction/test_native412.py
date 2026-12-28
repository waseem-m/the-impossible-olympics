"""Reduced replicas and tampered receipts. No scoring, fitting or restricted panels."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from . import events, native_proof as proof
from .coverage import support
from .ledger import atomic, keyfile
from .native_plan import signature
from .provenance import checksum


class Native(TestCase):
    def test_support_per_entrant(self):
        matched={}
        plan=[dict(key=k,tier='ordinary') for k in (1,2)]
        rows=[dict(p,physics='track',start='pose',sections=[1]) for p in plan]
        support(rows,plan,matched)
        support(rows[::-1],plan,matched)
        for r in (rows[0],dict(rows[1],tier='hard'),dict(rows[1],sections=[2]),
                  dict(rows[1],physics='other'),dict(rows[1],start='other')):
            with self.assertRaises(ValueError):support([rows[0],r],plan,matched)
        for label in ('panel','case'):
            pair=[dict(key=1,**{label:t}) for t in ('ordinary','both')]
            a=[dict(p,physics='track',start='pose') for p in pair]
            shared={}
            support(a,pair,shared)
            with self.assertRaises(ValueError):support([a[0],a[0]],pair,shared)

    def test_native_clock_restarts_and_cannot_change_other_actors(self):
        for sha,(name,_) in events.CATS.items():
            old=dict(body='cat',schema='tier1',source=name,checksum=sha,lifetime=4915200)
            rec=events.native_record(old)
            self.assertEqual((old['lifetime'],rec['lifetime']),(4915200,786432))
            obs=[1.,.36]
            for _ in range(2):
                act=events.native_actor(rec, lambda x:x[-1])
                values=[act(obs) for _ in range(258)]
                self.assertEqual((values[0],values[255:]),(1.,[1/256,0.,0.]))
                self.assertEqual(obs,[1.,.36])
            identity=lambda x:x
            self.assertIs(events.native_actor(dict(old,checksum='unknown'),identity),identity)

    def test_independent_comparators_do_not_change_selection(self):
        group='cat-running'
        def rows(times):
            return [dict(tier='ordinary',distance=10,metres=10 if t else 0,time=t,finish=bool(t)) for t in times]
        runs=dict(a=rows([8,8,8]),b=rows([3,3,None]),c=rows([1,None,None]),poor=rows([None]*3))
        field=dict(anchors=['c'],references=['poor'],extended_references=['poor'],
                   records={i:dict(name=i) for i in runs})
        selected=['a','b','c']
        long=events.extended(selected,runs,field)
        self.assertEqual(long,['a','b','c'])
        field['anchors']=[]
        long=events.extended(selected,runs,field)
        self.assertEqual(long,['a','b'])
        prior={'primary':{group:selected},'extended':{group:long}}
        for independent in (True,False):
            actual,extra=events.entrants(prior,{group:field},independent)
            self.assertEqual(extra['primary'][group],['poor'] if independent else [])
            self.assertNotIn('poor',prior['primary'][group])
            self.assertNotIn('c',actual['extended'][group])

    def test_native_tamper_rejected_at_release(self):
        with TemporaryDirectory() as tmp,patch.object(proof,'OUT',Path(tmp)),patch.object(proof,'LOCAL',Path(tmp)):
            root=Path(tmp)/'native'
            spec=dict(mode='reset',split='development',keys=[1],entries={'a':{'label':'a'}})
            token=signature(spec,spec['entries']['a'])
            evidence=root/'evaluations'/(token+'.json')
            atomic(evidence,{'rows':[]})
            plan=root/'legacy-finals.json'
            atomic(plan,{'design':{'study':spec}})
            result=root/'legacy-finals-complete.json'
            atomic(result,dict(registration=checksum(plan),summaries={'study':{'a':{'id':token}}},
                               checksums={token:checksum(evidence)}))
            tasks={}
            for job,source in [('legacy-finals',plan),('verified/legacy-finals',result),('native/'+token,evidence)]:
                path=keyfile(Path(tmp)/'receipts',job,'.json')
                atomic(path,dict(task=job,result=dict(sha=checksum(source))))
                tasks[job]=checksum(path)
            atomic(evidence,{'rows':['other']})
            with self.assertRaisesRegex(ValueError,'native score file'):
                proof.verify_release(tasks)

    def test_event_tamper_rejected_at_release(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            directory=root/'events/v1'
            eligible={'primary':{'cat-running':['a']}}
            extra={'primary':{'cat-running':[]}}
            roster=directory/'roster.json'
            atomic(roster,dict(fields={'cat-running':dict(ids=['a'])}))
            plan=directory/'dev.json'
            atomic(plan,dict(choices=eligible,eligible=eligible,comparators=extra,roster=checksum(roster)))
            row=directory/'dev/cat-running/primary/a.json'
            atomic(row,dict(rows=[]))
            proof_path=directory/'dev-verified.json'
            atomic(proof_path,dict(seal=checksum(plan),eligible=eligible,comparators=extra,next_eligible=eligible,
                                   receipts={'v1/dev/cat-running/primary/a.json':checksum(row)}))
            tasks={'events/v1':dict(sha=checksum(plan),tasks=1),
                   'events/v1/dev':dict(verified=checksum(proof_path))}
            atomic(row,dict(rows=['other']))
            with self.assertRaisesRegex(ValueError,'event score file'):
                proof.verify_events(root,tasks.__getitem__)

# Run the Access checks in the existing scheduler-accounted native evidence suite.
from . import access_checks
class Access(access_checks.Access):
    pass
