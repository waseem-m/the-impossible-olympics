"""End-to-end producer metadata, lifecycle, isolated generation and timer fixtures."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import app, capacity, follow, graph, observe, replay, view
from .test_isolation import fixture, write


def marker(path,at,body=None):
    write(path,body or {})
    os.utime(path,(at,at))


class EndToEnd(unittest.TestCase):
    def test_last_wave_to_diagnostic_and_dispute(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        t=follow.cut(29,14)
        c,v,p=fixture(root,t)
        out=root/'rl-eta-observer'
        ex=p/'execution-v2'
        ep=p/'final-endpoint-diagnostic-v1'
        grant=dict(observe.load(c/'grant.json'),pid=9,epoch='x',supplementary=0,generic_budget=0)
        gates=observe.load(c/'r41/status41.json')
        snap=observe.load(c/'status.json')
        snap.update(decisions=graph.CORE,measurements=510,
                    workload={st:dict(sealed=True,blocks=0) for st in graph.STUDIES})
        snap['done']['upstream']=[1,1]
        snap['workload']['III']['blocks']=1
        panel=dict(owner=[9],epoch='x',retired=True,active=0,registration='panel',stage='full',
                   mode='presentation',reason=capacity.PRIVATE_DONE,residual=0,generic=0)
        dashboard=dict(at=t-110,verified_at=t-50,blocks={},supplement='36,288 of 36,288 races committed')
        def receipt(name,when):
            marker(c/'receipts'/(sha256(name.encode()).hexdigest()+'.json'),when)
        for flag in ('transferred','first-verified.json','approved.json'):
            marker(ex/flag,t-2000)
        marker(ex/'retired.json',t-2000,dict(mode='retired-residual-v1'))
        marker(ex/'arena-hold.json',t-2200,dict(at=t-2200,stamp='same'))
        write(v/'common/extension.json',dict(extend=[]))
        def issue(stage=None,done=None,active=0,reason=None):
            nonlocal t
            t+=300
            if stage:
                write(ep/'status.json',dict(at=t-3,registration='experiment' if stage!='waiting' else None,
                     stage=stage,reason=reason or stage,done=done,active=active,slots=active,total=528))
            write(c/'grant.json',dict(grant,at=t-1,supplementary=active))
            write(c/'r41/status41.json',dict(gates,at=t-6))
            write(c/'status.json',dict(snap,at=t-6))
            write(ex/'status.json',dict(panel,at=t-2))
            marker(p/'status.json',dashboard['verified_at']+1,dashboard)
            with patch('time.time',return_value=t+.4):
                app.append(out/'capacity-samples.jsonl',capacity.sample(root,lambda:t))
                app.refresh(root,out,t)
            latest=observe.load(out/'latest.json')
            self.assertEqual(latest,observe.lines(out/'forecast.jsonl')[-1])
            self.assertEqual(latest['issue_id'],observe.load(out/'accuracy.json')['issue_id'])
            for file in ('index.html','STATUS.md'):
                self.assertIn(latest['issue_id'],(out/file).read_text())
            return {v['name']:v for v in latest['stages']}

        self.assertEqual(issue()['Critic III']['state'],'projected')
        receipt('complete/III',t+3)
        snap['workload']['III']['blocks']=0
        snap['expected']['III']=snap['slower']['III']=t+4
        grant.update(corrected=1)
        self.assertEqual(issue()['Critic III']['state'],'complete')
        receipt('publication/III',t+1)
        receipt('catalogue/III',t+2)
        receipt('review/package',t+230)
        grant.update(corrected=0)
        snap['expected']['all']=snap['slower']['all']=t+231
        snap.update(phase='mandatory studies verified')
        panel.update(mode='protected-only',reason="[Errno 2] No such file or directory: 'release-authority.json'")
        page=issue()
        self.assertEqual(page[follow.PACKAGE]['state'],'complete')
        self.assertEqual(page['Panel drainage']['state'],'conditional')
        intent=observe.load(c/'r41/publication-intent.json')
        authorization=dict(intent,proof='5'*64)
        write(c/'release-authority.json',authorization)
        write(c/'post-failure.json',dict(at=t-1,attempts=3))
        panel.update(mode='presentation',reason='Panel complete')
        rel=dict(build=intent['build'],delivery=gates['delivery'],proof=authorization['proof'])
        drain=t+10
        write(ex/'panel-drained.json',dict(at=drain,registration='panel',release=rel))
        page=issue('waiting',reason='Waiting for Arena restoration')
        self.assertEqual(page[follow.PUBLISH]['state'],'blocked')
        self.assertEqual(page['Panel drainage']['state'],'complete')
        write(ex/'arena-restored.json',dict(at=t+5,stamp='same',reason='Scoring drained'))
        dashboard.update(at=drain-1,verified_at=t+18,blocks={'supplementary':12},supplement_release=rel)
        self.assertNotEqual(issue('waiting')[follow.PANEL]['state'],'complete')
        dashboard.update(at=t+10,verified_at=t+50)
        self.assertEqual(issue('review',0,1)[follow.PANEL]['state'],'complete')
        marker(ep/'authorization/review.json',t+8)
        issue('trial',1,1)
        marker(ep/'authorization/trial.json',t+5)
        for i in range(4):
            start=max(1,132*i)
            page=issue('score-'+str(i),start,8)
            self.assertIn(f'{i} / 4',page[follow.DIAG]['note'])
            marker(ep/f'reports/{i+1}/verified.json',t+6)
            page=issue('report-'+str(i),132*(i+1),1)
            self.assertIn(f'{i} / 4',page[follow.DIAG]['note'])
        self.assertEqual(page['Diagnostic scoring']['state'],'complete')
        self.assertNotEqual(page[follow.DIAG]['state'],'complete')
        page=issue('complete',528,reason='All four groups verified')
        self.assertEqual(page[follow.DIAG]['state'],'complete')
        self.assertEqual(issue('waiting')[follow.DIAG]['actual'],page[follow.DIAG]['actual'])
        for reason in ('Changed report','All four groups verified'):
            self.assertEqual(issue('complete',528,reason=reason)[follow.DIAG]['state'],'disputed')
            self.assertEqual(observe.load(out/'accuracy.json')['milestones'][follow.DIAG]['n'],0)

    def test_all_counts_include_trial_once(self):
        from .diagnostic import _remaining
        for n in range(529):
            remaining=_remaining(n)
            self.assertEqual(n+sum(remaining),528)
            self.assertEqual(remaining[0],int(n==0))

    def test_causal_replay_limits(self):
        from .test_accuracy import snapshot
        rows=[snapshot(t) for t in range(0,901,180)]
        issues=[dict(at=t+1,issued_at=t+2,asof=t,stages=[],decisions=snapshot(t)['decisions'])
                for t in (0,360,720)]
        samples=[dict(at=t) for t in (1,300,801)]
        before=deepcopy((issues,samples,rows))
        proof=replay.replay(issues,samples,rows)
        self.assertEqual((proof['statuses'],proof['samples']),(5,2))
        self.assertEqual((issues,samples,rows),before)
        with self.assertRaises(ValueError):
            replay.replay(issues[::-1],samples,rows)
        with self.assertRaises(ValueError):
            replay.replay(issues,samples,rows[1:])
