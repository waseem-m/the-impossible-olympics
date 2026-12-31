"""Receipt withdrawals and late status delivery on synthetic counters only."""
import json
import unittest

from . import barriers, graph


PACKAGE='review/package'


def status(at,seconds,**fields):
    counters={k:seconds for k in ('seal','complete','publish','catalogue','report-end')}
    return dict(at=at,worker_seconds=counters,grant=dict(corrected=1),**fields)


def fixture():
    done={f'anchor/{p}':40 for p in ('Living',*graph.PARENTS)}
    for name in ('seal','complete','publication','catalogue'):
        done[name+'/Final']=90
    done[PACKAGE]=140
    return (dict(now=150,done=done,grant=dict(corrected=1)),
            [status(0,0),status(50,0),status(100,40),status(150,70)])


class Withdrawal(unittest.TestCase):
    def test_each_counter_needs_a_post_withdrawal_pair(self):
        for name in ('seal','complete','publication','catalogue','review'):
            key=PACKAGE if name=='review' else name+'/Final'
            price=barriers.infer if name in ('seal','complete') else barriers.closeout
            with self.subTest(key):
                s,rows=fixture()
                if key!=PACKAGE:
                    del s['done'][PACKAGE]
                price(s,rows)
                del s['done'][key]
                s.update(now=200,receipt_breaks=[key])
                restored=price(s,rows)[key]
                self.assertEqual(restored['elapsed'],0)
                s.update(receipt_breaks=[],timing_cache=json.loads(json.dumps(s['timing_cache'])))
                # A late status, a tie and the first later value can all
                # include service accrued before the withdrawal was seen.
                for t,v in ((180,80),(200,90),(250,125),(300,125)):
                    rows.append(status(t,v))
                    s['now']=t+10 if t>=200 else 200
                    model=price(s,rows)[key]
                    self.assertEqual(model['elapsed'],0)
                    self.assertFalse(model['fresh_attempt'])
                    self.assertEqual(model['seconds'],restored['seconds'])
                rows.append(status(350,132))
                s['now']=360
                model=price(s,rows)[key]
                self.assertEqual(model['elapsed'],17)
                self.assertEqual(graph.residual(model,'high'),model['high'])

    def test_bad_first_sample_cannot_seed_a_retry(self):
        for defect in ('blocked','unhealthy','omitted','invalid'):
            with self.subTest(defect):
                s,rows=fixture()
                del s['done'][PACKAGE]
                s.update(now=200,receipt_breaks=[PACKAGE])
                # Missing kinds normally imply zero before first use.
                if defect=='omitted':
                    for row in rows:
                        del row['worker_seconds']['report-end']
                barriers.closeout(s,rows)
                row=status(250,100)
                if defect=='blocked':
                    row['blocked']=[PACKAGE]
                elif defect=='unhealthy':
                    row['health']=False
                elif defect=='omitted':
                    del row['worker_seconds']['report-end']
                else:
                    row['worker_seconds']['report-end']=-1
                rows.extend((row,status(300,140)))
                s.update(now=300,receipt_breaks=[])
                self.assertEqual(barriers.closeout(s,rows)[PACKAGE]['elapsed'],0)
                rows.append(status(350,149))
                s['now']=350
                self.assertEqual(barriers.closeout(s,rows)[PACKAGE]['elapsed'],9)

    def test_withdrawal_survives_unavailable_status_or_price(self):
        for sample in ([],[status(150,70)]):
            with self.subTest(sample):
                s,rows=fixture()
                del s['done'][PACKAGE]
                s.update(now=200,receipt_breaks=[PACKAGE])
                barriers.closeout(s,sample)
                s.update(now=250,receipt_breaks=[])
                rows.append(status(250,135))
                self.assertEqual(barriers.closeout(s,rows)[PACKAGE]['elapsed'],0)

    def test_each_disappearance_starts_a_new_attempt(self):
        for key,price in ((PACKAGE,barriers.closeout),('complete/Final',barriers.infer)):
            with self.subTest(key):
                s,rows=fixture()
                for t in (200,400):
                    price(s,rows)
                    del s['done'][key]
                    s['now']=t
                    self.assertEqual(price(s,rows)[key]['elapsed'],0)
                    rows.append(status(t+50,t))
                    s['now']=t+50
                    self.assertEqual(price(s,rows)[key]['elapsed'],0)
                    rows.append(status(t+100,t+8))
                    s['now']=t+100
                    self.assertEqual(price(s,rows)[key]['elapsed'],8)
                    s['done'][key]=t+90

    def test_old_cache_cannot_certify_when_a_withdrawal_was_seen(self):
        s,rows=fixture()
        del s['done'][PACKAGE]
        # Legacy restarts held the last visible status before detection.
        s.update(now=300,timing_cache={'restarts':{PACKAGE:150}})
        rows.extend((status(250,100),status(300,130)))
        self.assertEqual(barriers.closeout(s,rows)[PACKAGE]['elapsed'],0)
        rows.extend((status(350,135),status(400,140)))
        s['now']=400
        self.assertEqual(barriers.closeout(s,rows)[PACKAGE]['elapsed'],5)

    def test_overlapping_withdrawals_exclude_predecessor_service(self):
        s,rows=fixture()
        first,second='complete/Final','complete/I'
        s['done'][second]=140
        barriers.infer(s,rows)
        del s['done'][first],s['done'][second]
        s.update(now=200,receipt_breaks=[first,second])
        barriers.infer(s,rows)
        rows.extend((status(250,100),status(300,130)))
        s.update(now=300,receipt_breaks=[])
        s['done'][first]=290
        self.assertEqual(barriers.infer(s,rows)[second]['elapsed'],0)
        rows.append(status(350,143))
        s['now']=350
        self.assertEqual(barriers.infer(s,rows)[second]['elapsed'],13)
