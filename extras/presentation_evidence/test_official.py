"""Disposable evidence fixtures only. No training packages, workers or evaluation banks."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from . import official as o


class Official(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name)
        self.local = self.workspace / 'rl-correction-local'
        self.out = self.local / o.VERSION
        self.local.mkdir()
        self.db = self.local / 'work.sqlite'
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute('CREATE TABLE task (id TEXT PRIMARY KEY,status TEXT,token TEXT,receipt TEXT)')
        lineage = self.save(self.out/'lineage.json', {})
        self.protocol = self.save(self.out/'protocol.json', dict(version=o.VERSION, lineage=lineage))
        self.save(self.local/'r41/active.json', dict(semantics='current', lineage=lineage, protocol=self.protocol))

    @staticmethod
    def save(file, value):
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(json.dumps(value, sort_keys=True))
        return o.sha(file.read_bytes())

    def done(self, job, **result):
        token = 'token-' + job
        file = self.local / 'receipts' / (o.sha(job.encode()) + '.json')
        checksum = self.save(file, dict(task=job, token=token, result=result))
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute('INSERT OR REPLACE INTO task VALUES (?,?,?,?)', (job, 'done', token, checksum))

    def released(self):
        return [x for x in o.collect(self.workspace) if x['status'] != 'pending']

    def test_missing_is_read_only(self):
        workspace = self.workspace / 'absent'
        self.assertEqual(o.collect(workspace)[0]['status'], 'pending')
        self.assertFalse(workspace.exists())
        self.assertFalse(self.released())
        self.assertFalse((self.out/'native').exists())

    def test_joint_support_and_alignment(self):
        panel = [dict(key=i, tier='hard') for i in range(25)]
        a = [dict(**q, finish=True, distance=24, time=4, start='equal', layout=[], physics='p') for q in panel]
        b = [dict(r, time=6, finish=i < 19) for i, r in enumerate(a)]
        shared = {}
        o.aligned(a, panel, 24, shared)
        self.assertEqual(o.counts(a, b)[-2:], [19, '—'])
        b[19]['finish'] = True
        self.assertEqual(o.counts(a, b)[-2:], [20, 2])
        b[19]['start'] = 'different'
        with self.assertRaises(ValueError):
            o.aligned(b, panel, 24, shared)
        self.assertFalse(o.visible(dict(view='academy:alternate')))

    def test_native_group_needs_entire_block_and_bound_actor(self):
        folder = self.out / 'native'
        entries = {'frozen-parent': dict(base=dict(frozen='unused'), original='ref'),
                   '1-control': dict(run='run', age=123)}
        g = dict(mode='track', split='independent', count=2, line=50, cap=20, entries=entries,
                 cases=[dict(key=i, tier='ordinary') for i in range(2)])
        plan = dict(lineage=o.sha((self.out/'lineage.json').read_bytes()), semantics='current',
                    design={'follow/domain-randomization/seal-independent': g})
        seal = self.save(folder/'earlier.json', plan)
        self.done('earlier', sha=seal)
        self.done('prior/run/123', actor='actor', age=123)
        for entry, expected in zip(entries.values(), ['ref', 'actor']):
            self.assertFalse(self.released())
            key = o.native_token(g, entry)
            rows = [dict(**q, finish=True, distance=50, time=12, start='p', physics='p', sections=[])
                    for q in g['cases']]
            file = folder / 'evaluations' / (key + '.json')
            packet = dict(id=key, actor=expected, rows=rows, registration=seal, row_hash=o.digest(rows),
                          semantics='current')
            self.done('native/' + key, sha=self.save(file, packet), cases=2)
        row = next(row for row in self.released()[0]['rows'] if row[0] == '1-control')
        self.assertEqual(row[-2:], [2, '—'])
        for edit in [dict(actor='wrong'), dict(semantics='old'), dict(registration='wrong'), dict(row_hash='bad')]:
            self.done('native/' + key, sha=self.save(file, dict(packet, **edit)), cases=2)
            self.assertFalse(self.released())
        self.done('native/' + key, sha=self.save(file, packet), cases=2)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute('UPDATE task SET token=? WHERE id=?', ('older', 'native/' + key))
        self.assertFalse(self.released())

    def test_completed_curve_requires_three_seeds_and_both_splits(self):
        rows = []
        for s in o.SEEDS:
            i = f'Fast-w128-{s}-393216'
            self.done(f'fit/Fast-w128/{s}/393216', actor=str(s))
            self.done('measure/' + i, dev=['a','b'], validation=['c','d'])
            for split, counts in [('dev', (36,24,12)), ('validation', (96,48,32))]:
                for m in (24,48):
                    for tier, n in zip(o.TIERS, counts):
                        rows.append(dict(seed=s, career='Fast-w128', age=393216, stage='I', metres=m,
                                         id=i, actor=str(s), split=split, tier=tier, n=n, finishes=10,
                                         parent_joint=9, parent_rate=.5, parent_paired_speed=None))
        path = self.out/'reports/points/Fast-w128-393216.json'
        for sample in (rows[:-1], rows[:-1]+rows[:1]):
            self.done('curve/Fast-w128/393216', sha=self.save(path, sample))
            self.assertFalse(self.released())
        self.done('curve/Fast-w128/393216', sha=self.save(path, rows))
        self.assertEqual([len(x['rows']) for x in self.released()], [18, 18])
        self.assertTrue(all(x['status'] == 'development' for x in self.released()))

    def test_final_release_requires_lock_and_each_confirmation_ticket(self):
        root = self.out / 'studies/Final'
        request = dict(stage='Final', registration=self.protocol, prior=None)
        rec = dict(checksum='parent', schema='s', view='', recipe={})
        identity = o.digest([o.VERSION, 'current', 'parent', 's', '', 'native', {}, False, False])
        seal = dict(study='Final', primary='Living', qualified_primary='Living',
                    records={'Living':rec}, identities={'Living':identity}, allowed=[],
                    protocol=self.save(root/'protocol.json', request),
                    inputs=self.save(root/'selection-inputs.json', {}),
                    selection=self.save(root/'selection.json', {}),
                    extension=self.save(root/'extension.json', {}),
                    keys=[list(range(a, a+176)) for a in (2132000000,2132001000,2132002000)])
        sha = self.save(root/'confirmation-lock.json', seal)
        self.done('seal/Final', seal=o.digest(seal))
        metrics = {tier:dict(finishes=0, n=n, pace=None) for tier,n in zip(o.TIERS, (288,144,96))}
        scores = dict(primary='Living', metrics={'Living':{'1':metrics,'2':metrics}})
        hashes = {f'Living/{n}/{b}': f'receipt{n}{b}' for n in (1,2) for b in range(3)}
        proof = dict(study='Final', seal=o.digest(seal), decisions=seal['selection'], receipts=hashes,
                     manifest=self.save(root/'confirmed-receipts.json', hashes),
                     verdict=self.save(root/'verdict.json', scores))
        self.done('complete/Final', proof=self.save(root/'complete.json', proof), stage='Final', seal=o.digest(seal))
        findings = dict(seal=sha, stage='Final', size=1, primary='Living', champions=[], parent_gains=[],
                        ineligible=['x'], n=1, recommendation='Retain Living.')
        self.save(self.out/'reports/Final-finding.json', findings)
        self.done('publication/Final', findings=findings)
        for b in range(3):
            self.assertFalse(self.released())
            self.done(f'confirm/Final/Living/{b}', **{n:f'receipt{n}{b}' for n in ('1','2')})
        self.assertIn('Retain Living', self.released()[0]['note'])
        self.save(root/'confirmation-lock.json', dict(seal, allowed=['Living']))
        self.assertFalse(self.released())


    def test_fixed_event_only_after_collector_and_with_frozen_roles(self):
        root = self.out / 'native/events/v2'
        fields = {name:dict(ids=['a'], records={'a':dict(checksum='a', name='runner')},
                            anchors=['a'], primary={'line':24})
                  for name in ('biped-running', 'biped-hurdles', 'cat-running', 'cat-hurdles')}
        roster = self.save(root/'roster.json', dict(version='v2', semantics='current', fields=fields))
        eligible = {'primary': {group:['a'] for group in fields}}
        extras = {'primary': {group:[] for group in fields}}
        panel = [dict(key=i,tier='ordinary') for i in range(32)]
        stage = dict(panel=panel, roster=roster, choices=eligible, eligible=eligible, comparators=extras)
        seal = self.save(root/'dev.json', stage)
        self.done('events/v2', sha=seal, tasks=4)
        rows = [dict(**r, finish=True, time=6, physics='p', start='s', distance=24, layout=[]) for r in panel]
        packet = dict(actor='a', stamp=o.digest(rows), rows=rows, adapter='current', seal=seal)
        receipts, panels = {}, {}
        for group in fields:
            name = f'v2/dev/{group}/primary/a.json'
            receipts[name] = self.save(root.parent/name, packet)
            self.done(f'events/v2/dev/{group}/primary/a', sha=receipts[name], count=32)
            panels[group+'-primary'] = {'a':{'ordinary':dict(n=32, finishes=32)}}
        evidence = dict(seal=seal, receipts=receipts, eligible=eligible, comparators=extras,
                        next_eligible={}, panels=panels)
        self.assertFalse(self.released())
        self.done('events/v2/dev', verified=self.save(root/'dev-verified.json', evidence))
        self.assertEqual(len(self.released()), 4)
        self.save(root.parent/name, dict(packet,actor='other'))
        self.assertFalse(self.released())


    def test_living_completeness_reactive_layout_and_identity(self):
        root=self.out/'ancestry/tier'
        ids=[(s,a) for s in range(74111,74114) for a in ('ordinary','randomized','adversarial')]
        actors={f'{s}-{a}':f'actor-{s}-{a}' for s,a in ids}
        lineage=self.save(self.out/'lineage.json',dict(tier={t:dict(parent='base') for t in actors}))
        protocol=self.save(self.out/'protocol.json',dict(version=o.VERSION,lineage=lineage))
        self.save(self.local/'r41/active.json',dict(semantics='current',lineage=lineage,protocol=protocol))
        seal=self.save(root/'sealed.json',dict(actors=actors))
        self.done('tier-layout',sha=self.save(root/'challenge.json',dict(seal=seal)))
        for seed,arm in [(0,'parent'),*ids]:
            tag=f'{seed}-{arm}'
            actor=actors.get(tag,'base')
            if seed:
                self.save(root/'motor'/tag/'done.json',dict(decisions=98304,actor=actor,
                          parent='base',method=arm,seed=seed+10000))
            rows=[dict(key=k,panel=t,start=str(k),legal=True,prefix=3,time=4,stop=2000,
                       hit=0,fall=0,choice=-1) for k in range(2131400000,2131400096)
                  for t in ('ordinary','height','spacing','both')]
            if seed:
                rows.extend(dict(key=k,panel='attacked',start=str(k),legal=False,
                                 time=None,choice=seed%6) for k in range(2131401000,2131401096))
            self.assertFalse(self.released())
            path=root/'final'/(tag+'.json')
            self.done('tier-score/'+tag,episodes=len(rows),sha=self.save(path,dict(
                      seed=seed,arm=arm,actor=actor,sealed=seal,body='biped',rows=rows)))
        result=self.released()[0]
        self.assertEqual(len(result['rows']),49)
        self.assertEqual(result['rows'][-1][-2:],['—','—'])
        self.assertEqual(result['rows'][-2][-2:],[96,0])
        self.save(path,dict(bad=True))
        self.assertFalse(self.released())

    def test_sd_matching_preserves_registered_rate_and_seed(self):
        arms={'1:control','1:control-half','2:control-r2'}
        for arm in ('1:k0-half','1:kl-half'):
            self.assertEqual(o.distillation_control(arm,arms),'1:control-half')
        self.assertEqual(o.distillation_control('2:tuned-r2',arms),'2:control-r2')
        self.assertEqual(o.distillation_control('1:k0',arms),'1:control')
        for missing in ('1:control','2:k0','2:k0-half','1:tuned-r2','parent'):
            self.assertIsNone(o.distillation_control(missing,arms))
