from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest import TestCase
from unittest.mock import Mock

from fixed_race.admitted_hpo import Backfill
from fixed_race.worker_capacity import Gate, PriorityPool


class CapacityTests(TestCase):
    def test_priority_claim_waits_for_existing_generic_workers(self):
        with TemporaryDirectory() as root:
            gate=Gate(root)
            self.assertEqual(gate.demand(),16)
            gate.begin()
            gate.workers=Mock(return_value=20)
            complete=Event()
            thread=Thread(target=lambda:(gate.claim(6),complete.set()),daemon=True)
            thread.start()
            try:
                self.assertFalse(complete.wait(.1))
                self.assertEqual(gate.demand(),6)
            finally:
                gate.workers.return_value=14
                thread.join(2)
            self.assertTrue(complete.is_set())
            gate.finish()
            self.assertEqual(gate.demand(),0)

    def test_reservation_shrinks_as_futures_complete(self):
        pool=Mock()
        gate=Mock()
        gate.request.exists.return_value=True
        futures=[Future() for _ in range(3)]
        pool.submit.side_effect=futures
        shared=PriorityPool(pool,gate,20)
        shared.plan(3)
        for _ in futures:
            shared.submit(None)
        futures[0].set_result(None)
        shared.plan(2)
        for job in futures[1:]:
            job.set_result(None)
        shared.plan(0)
        self.assertEqual([c.args[0] for c in gate.claim.call_args_list],[3,2,0])

    def test_yield_marks_only_as_many_training_workers_as_needed(self):
        with TemporaryDirectory() as root:
            runner=Backfill.__new__(Backfill)
            runner.yields=Path(root)
            runner.active={"score":(None,None,None,3.),"warm":(None,None,False,1.),
                           "new":(None,None,True,2.)}
            runner.yield_training(2)
            runner.yield_training(2)
            self.assertEqual([p.name for p in runner.yields.iterdir()],["new"])
