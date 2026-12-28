"""Disposable release-boundary tests. Set CORRECTION_SRC to the reviewed extras/correction.

Exercise the actual ledger, receipt filter, point grid, native/event verification and
release digests. All inputs are synthetic. No simulation, gate access, or publication.
"""
import ast
from collections import defaultdict
import contextlib
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


def load(src, scope, name, symbols):
    """Run only named definitions. Inject relative module dependencies in the fixture."""
    path = src / (name + '.py')
    module = ast.parse(path.read_text(), str(path))
    names = set(symbols.split())
    keep = []
    for node in module.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            symbol = node.targets[0].id
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            symbol = node.name
        else:
            continue
        if symbol in names:
            if isinstance(node, ast.FunctionDef):
                node.body = [n for n in node.body if not (isinstance(n, ast.ImportFrom) and n.level)]
            keep.append(node)
            names.remove(symbol)
    if names:
        raise AssertionError(f'Missing definitions in {path}: {names}')
    module.body = keep
    exec(compile(module, str(path), 'exec'), scope)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Isolation(unittest.TestCase):
    def setUp(self):
        extras = Path(__file__).resolve().parents[1]
        src = extras / 'correction'
        if not src.exists():
            src = extras.parents[1] / 'rl-correction413/extras/correction'
        src = Path(os.environ.get('CORRECTION_SRC', src))
        if not src.is_dir():
            self.skipTest('Provide the reviewed correction package via CORRECTION_SRC')
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.local = self.root / 'rl-correction-local'
        self.out = self.local / 'synthetic'
        self.report = self.out / 'reports'
        self.side = self.root / 'rl-presentation-local/supplement/work.sqlite'
        self.tier = self.out / 'synthetic-layouts'
        env = dict(LOCAL=self.local, OUT=self.out, REPORT=self.report, ROOT=self.out,
                   json=json, sha256=hashlib.sha256, hashlib=hashlib, product=product,
                   sqlite3=sqlite3, contextlib=contextlib, tier_root=lambda: self.tier)
        load(src, env, 'ledger', 'DDL Board keyfile')
        load(src, env, 'provenance', 'checksum digest check')
        load(src, env, 'inventory', 'read')
        load(src, env, 'native_plan', 'signature')
        load(src, env, 'contracts', 'BASE START END FIRST ADDED GRID ARMS SEEDS STUDIES '
             'ORIGINAL RUNS NEW branch crit')
        load(src, env, 'events', 'GROUPS entrants')
        load(src, env, 'native_proof', 'verify_release verify_events')
        load(src, env, 'closeout', 'cells required_proofs output_hashes verify_cells check_files')
        self.api = SimpleNamespace(**env)
        self.board = self.api.Board(self.local)
        self.addCleanup(self.board.db.close)
        self.db = self.board.db
        self.src = src

    def receipt(self, job, result, kind='fixture', **params):
        self.board.add(job, kind, 10, params)
        token = self.api.digest(job)
        path = self.api.keyfile(self.local / 'receipts', job, '.json')
        sha = save(path, dict(token=token, task=job, result=result))
        self.db.execute("UPDATE task SET status='done', token=?, receipt=? WHERE id=?",
                        (token, sha, job))

    def native(self):
        root = self.out / 'native'
        for study in ('legacy-finals', 'earlier'):
            spec = dict(mode='track', entries={'sample': dict(run=study)})
            token = self.api.signature(spec, spec['entries']['sample'])
            plan = save(root / f'{study}.json', dict(design={'group': spec}))
            score = save(root / 'evaluations' / f'{token}.json', dict(id=token))
            final = save(root / f'{study}-complete.json', dict(
                registration=plan, checksums={token: score},
                summaries={'group': {'sample': dict(id=token)}}))
            self.receipt(study, dict(sha=plan))
            self.receipt('native/' + token, dict(sha=score))
            self.receipt('verified/' + study, dict(sha=final))
        lock = save(self.tier / 'sealed.json', {})
        test = save(self.tier / 'bank/test.json', ['synthetic'])
        self.receipt('tier-layout', dict(sha=save(self.tier / 'challenge.json', dict(test=test, seal=lock))))
        for tag in ['0-parent'] + [f'{s}-{a}' for s, a in product(
                (74111, 74112, 74113), ('ordinary', 'randomized', 'adversarial'))]:
            sha = save(self.tier / 'final' / f'{tag}.json', dict(sealed=lock))
            self.receipt('tier-score/' + tag, dict(sha=sha))

        for version in ('v1', 'v2'):
            base = root / 'events' / version
            ids = {g: ['athlete'] for g in self.api.GROUPS}
            fields = {g: dict(ids=v, references=['control'], extended_references=['control'])
                      for g, v in ids.items()}
            roster = save(base / 'roster.json', dict(fields=fields))
            eligible = dict(primary=ids)
            previous, result = f'events/{version}', {}
            for split in ('dev', 'validation', 'independent'):
                choices, extra = self.api.entrants(eligible, fields, split == 'independent')
                roles = dict(eligible=eligible, comparators=extra)
                plan = save(base / f'{split}.json', dict(roster=roster, choices=choices, **roles))
                proofs = {}
                prefix = f'events/{version}/{split}'
                for distance, groups in choices.items():
                    for group, names in groups.items():
                        for name in names:
                            path = base / split / group / distance / f'{name}.json'
                            sha = save(path, dict(actor=name, seal=plan))
                            proofs[str(path.relative_to(root / 'events'))] = sha
                            self.receipt(f'{prefix}/{group}/{distance}/{name}', dict(sha=sha))
                self.receipt(previous, dict(sha=plan, tasks=len(proofs), **result))
                eligible = dict(primary=ids)
                if split == 'validation' and version == 'v2':
                    eligible['extended'] = ids
                verified = save(base / f'{split}-verified.json', dict(
                    seal=plan, receipts=proofs, next_eligible=eligible, **roles))
                previous, result = prefix, dict(verified=verified)
            self.receipt(previous, result)

    def release(self):
        api = self.api
        self.native()
        save(self.local / 'r41/active.json', {'build': 'synthetic'})
        save(self.out / 'lineage.json', dict(summary='fixture'))
        points, checkpoints = defaultdict(list), {}
        for g, seed, age, split, metres, tier in sorted(api.cells()):
            key = (g, seed, age)
            actor = api.digest(key)
            if key not in checkpoints:
                checkpoints[key] = dict(actor=actor)
                self.receipt(f'fit/{g}/{seed}/{age}', checkpoints[key])
            points[g, age].append(dict(career=g, seed=seed, age=age, actor=actor,
                                       split=split, metres=metres, tier=tier))
        self.assertEqual((len(points), len(checkpoints)), (170, 510))
        for (g, age), rows in points.items():
            sha = save(self.report / 'points' / f'{g}-{age}.json', rows)
            self.receipt(f'curve/{g}/{age}', dict(sha=sha), 'report', career=g, age=age)
        for stage in api.STUDIES:
            for item in api.required_proofs(stage):
                save(self.out / item, dict(stage=stage))
            proof = api.checksum(self.out / 'studies' / stage / 'complete.json')
            self.receipt('complete/' + stage, dict(proof=proof))
            self.receipt('publication/' + stage, dict(findings=stage))
        # Stand in for model reads, gates, rendering and publication. Keep the actual
        # official SQL, receipt joins, numerical grid and closeout file checks intact.
        env = dict(vars(api), Board=lambda: self.board, beat=lambda: None,
                   check_access=lambda **kw: self.assertEqual(kw, {'delivery': True}),
                   validate=lambda path, a: checkpoints[path.parent.name, int(path.name), a],
                   curve=lambda career, age, verify: api.checksum(
                       self.report / 'points' / f'{career}-{age}.json'),
                   work=lambda s: self.out / 'studies' / s, summary=lambda s: s,
                   evidence=SimpleNamespace(validation=lambda s: dict(stage=s)),
                   refresh=dict, semantics=lambda: 'synthetic', data=SimpleNamespace(freeze=save),
                   closeout=api)
        # Discover the exact registered list of export names without reading real reports.
        exports = dict(vars(api), checksum=lambda p: save(p, p.name))
        load(self.src, exports, 'closeout', 'output_hashes')
        exports['output_hashes'](self.report)
        api.package = api.check_files
        load(self.src, env, 'presentation', 'verify_release')
        return env['verify_release']

    def test_disposable_ledger_isolation(self):
        verify = self.release()
        frozen = self.report / 'verification.json'
        baseline = verify()
        original = frozen.read_bytes()
        self.assertFalse(self.side.exists())
        self.side.parent.mkdir(parents=True)
        with contextlib.closing(sqlite3.connect(self.side, isolation_level=None)) as db:
            db.execute('CREATE TABLE batches(id TEXT PRIMARY KEY, status TEXT)')
            for state in ('pending', 'running', 'interrupted', 'failed', 'deferred', 'completed'):
                with self.subTest(state=state):
                    db.execute('INSERT OR REPLACE INTO batches VALUES (?,?)', ('events/v2', state))
                    self.assertEqual(verify(), baseline)
                    self.assertEqual(frozen.read_bytes(), original)
        self.side.write_bytes(b'corrupted supplement')
        self.assertEqual(verify(), baseline)
        self.assertEqual(frozen.read_bytes(), original)
        # Negative controls. The same failures in the official ledger must block release.
        self.board.add('supplement', 'optional', 70, {})
        with self.assertRaisesRegex(ValueError, 'supplement'):
            verify()
        self.db.execute("DELETE FROM task WHERE id='supplement'")
        with self.board.transaction():
            self.db.execute("DELETE FROM task WHERE id='events/v2'")
            with self.assertRaises(KeyError):
                verify()
        self.assertEqual(frozen.read_bytes(), original)

    def test_optional_entry_is_held_and_official_release_stays_strict(self):
        from . import followups
        verify=self.release()
        for k,kind in [('spacing/0/diagnostic','branch-gap'),('spacing/route-0','branch-route'),
                       ('spacing/complete','branch-ready'),('final-routing','branch-plan')]:
            self.receipt(k,{"source":"disposable"},kind)
        baseline=verify()
        expected=(self.report/'verification.json').read_bytes()
        followups.apply(self.db)
        self.board.add('conditional','branch-start',55,{},followups.DEPS)
        self.assertEqual(followups.status(self.db),followups.STATUS)
        self.assertEqual(verify(),baseline)
        self.assertEqual((self.report/'verification.json').read_bytes(),expected)
        for k in ('spacing/0/diagnostic','spacing/route-0','spacing/complete','final-routing'):
            self.db.execute("UPDATE task SET status='ready' WHERE id=?",(k,))
            with self.assertRaisesRegex(ValueError,k):
                verify()
            self.db.execute("UPDATE task SET status='done' WHERE id=?",(k,))
        self.assertEqual(verify(),baseline)

    def test_mandatory_corruption_and_alias(self):
        verify = self.release()
        verify()
        p = self.out / 'native/events/v2/independent/cat-running/extended/control.json'
        save(p, {'actor': 'other'})
        with self.assertRaisesRegex(ValueError, 'event score file'):
            verify()
        # The same underlying score key cannot be issued under a second registration.
        q, entry = dict(mode='track'), dict(run='example')
        key = 'native/' + self.api.signature(q, entry)
        args = dict(group=q, participant=entry, registration='locked')
        self.board.add(key, 'native', 46, args, ['earlier'])
        with self.assertRaisesRegex(ValueError, 'changed task'):
            self.board.add(key, 'native', 46, dict(args, registration='other'), ['earlier'])
        with self.assertRaisesRegex(ValueError, 'changed prerequisites'):
            self.board.add(key, 'native', 46, args, ['legacy-finals'])
