"""Synthetic issue-time, observation-window and occupancy tests."""
import json
import unittest

from eta_observer.accuracy import concurrent


def forecast(at=0, **fields):
    row = dict(at=at, issued_at=at, asof=at, decisions=10*at, model_version="new",
               training_15m=11, projected={
                   "panel":{"15":64,"30":112,"60":256},
                   "diagnostic":{"15":16,"30":80,"60":144},
                   "workers":{"15":8,"30":5,"60":3}})
    row.update(fields)
    return row


class Prospective31Tests(unittest.TestCase):
    def test_training_15m_same_origin_and_maturity(self):
        truth = [dict(at=t,decisions=10*t) for t in (0,900,1800)]
        history = [forecast(), forecast(issued_at=202), forecast(900)]
        self.assertEqual(concurrent(history, [], 899, truth)["new"]["training"]["15"]["n"],0)
        scored = concurrent(history, [], 900, truth)["new"]["training"]["15"]
        self.assertEqual((scored["n"], scored["bias"], scored["mae"]), (1,1,1))
        self.assertEqual(concurrent(history, [], 1800, truth)["new"]["training"]["15"]["n"],2)
        self.assertEqual(concurrent([forecast()], [], 1800, truth[::2])["new"]["training"]["15"]["n"],0)

    def test_delayed_refresh_is_unavailable_until_observed(self):
        # No exact timestamp is known. True progress at t=900 may be 32..80.
        a = dict(start=600, verified_at=700, at=750, panel=32)
        b = dict(start=1100, verified_at=1200, at=1330, panel=80)
        samples = [a,dict(a,at=1100),b]
        def metric(now):
            return concurrent([forecast()], samples, now)["new"]["panel"]["15"]
        self.assertEqual(metric(1329)["n"],0)
        m = metric(1330)
        self.assertEqual((m["n"],m["n_interval"],m["mae"],m["bias"]),(1,1,8,8))
        self.assertEqual((m["mae_low"],m["mae_high"]), (0,32))
        # A future or incompatible status cannot count as a new measurement.
        samples[-1] = dict(b,at=1199)
        self.assertEqual(metric(2000)["n"],0)
        samples[-1] = dict(b,panel=0)
        self.assertEqual(metric(2000)["n"],0)
        samples[-1] = dict(b,at=4000,start=3000,verified_at=3100)
        self.assertEqual(metric(4000)["n"],0)

    def test_diagnostic_exact_targets_null_wait_and_issue_timing(self):
        samples = [dict(at=t+10,diagnostic_at=t,diagnostic=n)
                   for t,n in ((0,None),(900,16),(1800,64),(3600,176))]
        r = concurrent([forecast()],samples,3610)["new"]["diagnostic"]
        self.assertEqual([r[k]["mae"] for k in ("15","30","60")],[0,16,32])
        late = concurrent([forecast(issued_at=905)],samples,3610)["new"]["diagnostic"]
        self.assertEqual(late["15"]["n"],0)
        self.assertEqual(late["60"]["n"],0)
        samples.append(dict(at=4515,diagnostic_at=4505,diagnostic=256))
        self.assertEqual(concurrent([forecast(issued_at=905)],samples,4515)["new"]["diagnostic"]["60"]["n"],1)
        self.assertEqual(concurrent([],samples,3610),{})

    def test_worker_seconds_are_estimates_and_gaps_are_excluded(self):
        samples = [dict(at=t,workers=6 if t<=420 else 12,epoch=1) for t in range(0,901,60)]
        def evaluate(s):
            return concurrent([forecast()],s,1000)["new"]["workers"]["15"]
        score=evaluate(samples)
        self.assertAlmostEqual(score["mae"],1)
        self.assertAlmostEqual(score["bias"],-1)
        self.assertLess(score["mae_low"],score["mae"])
        self.assertGreater(score["mae_high"],score["mae"])
        self.assertEqual(score["n"],1)
        self.assertEqual(evaluate(samples[:5]+samples[6:])["n"],0)
        for invalid in ({"workers":None},{"epoch":2},{"workers":22}):
            self.assertEqual(evaluate([*samples[:-1],dict(samples[-1],**invalid)])["n"],0)
        self.assertEqual(evaluate([dict(x,workers=0) for x in samples])["mae"],8)

    def test_completed_stages_do_not_accumulate_trivial_predictions(self):
        issue = forecast(total=0,telemetry=dict(panel=36288,diagnostic_batches=528))
        samples = [dict(at=t,workers=0,start=t,verified_at=t,panel=36288,
                        diagnostic_at=t,diagnostic=8448) for t in range(0,901,60)]
        result = concurrent([issue],samples,900,[dict(at=900,decisions=0)])["new"]
        for key in ("training","workers","panel","diagnostic"):
            self.assertEqual(result[key]["15"]["n"],0)

    def test_milestones_compare_only_issued_forecasts_by_revision(self):
        def item(t,eta,revision="new",state="projected",issue=None):
            stage = dict(name="Package",eta=eta,low=eta-30,high=eta+30,state=state)
            if state=="complete":
                stage["actual"]=700
            return forecast(t, issued_at=t+1 if issue is None else issue,
                            model_version=revision,stages=[stage])
        history = [item(0,580), item(300,700), item(410,750,"old"),
                   item(600,800,issue=725), item(900,700,state="complete")]
        early=concurrent(history,[],900)["new"]["milestones"]["Package"]
        self.assertEqual(early["n"],0)
        metrics=concurrent(history,[],901)
        latest=metrics["new"]["milestones"]["Package"]
        self.assertEqual((latest["n"],latest["coverage_pct"],latest["volatility_minutes"]),(2,50,2))
        self.assertEqual((latest["mae_minutes"],latest["bias_minutes"]),(1,-1))
        self.assertEqual(metrics["old"]["milestones"]["Package"]["n"],1)
        json.dumps(metrics,allow_nan=False)
