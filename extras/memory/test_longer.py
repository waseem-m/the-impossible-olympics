from unittest import TestCase
import torch

from memory import train
from memory.longer import (plan, tests, saves, lessons, preparation, ALL, REGULAR,
                           Later, reference_calendar, EXAM, WIDTH, MAJOR, rate)


class Double(TestCase):
    def test_doses(self):
        for a,prep in zip(ALL,(0,128,64,128,64,128),strict=True):
            self.assertEqual(preparation(a),prep)
            order = plan(a)
            self.assertEqual(len(order),WIDTH)
            self.assertEqual(order.count("race"),3*(256-prep))
            self.assertEqual(order[3*prep:],["race"]*(WIDTH-3*prep))
            self.assertTrue(set(k for k,_ in tests(a)) <= saves(a))
            for u in MAJOR:
                self.assertEqual(tests(a)[3*u,"race"],EXAM)
            for skill,m,end in lessons(a):
                self.assertEqual(order[3*m-1],skill)
                self.assertEqual(order[3*end-1],skill)
                self.assertNotEqual(order[3*end],skill)
                self.assertEqual(tests(a)[3*m,skill],tests(a)[3*end,skill])
            for k in (64,128):
                self.assertEqual(order[:3*(k+prep)].count("race"),3*k)
            if a in REGULAR:
                self.assertEqual(order[:384],train.curriculum(a,4101)[0])

    def test_defer(self):
        actor = torch.nn.Linear(64,6)
        bank = Later(99,30.)
        self.assertTrue(bank.rolling)
        self.assertEqual(bank.weight,0.)
        bank.bank = torch.zeros((8192,64))
        states, labels = bank.draw(actor)
        self.assertTrue(torch.allclose(labels,actor(states)))
        self.assertFalse(labels.requires_grad)
        for _ in range(4):
            x = torch.zeros((2048,64))
            x[:,18] = 1.
            bank.capture(x.numpy())
        bank.seal(actor)
        with torch.no_grad():
            actor.bias.add_(.25)
        states,old = bank.draw(actor)
        self.assertFalse(torch.allclose(old,actor(states)))
        self.assertTrue((states[:,:,18]==1.).all())
        self.assertEqual(bank.weight,30.)
        self.assertFalse(bank.rolling)

    def test_calendar_restores(self):
        with self.assertRaisesRegex(RuntimeError,"stop"),reference_calendar():
            self.assertEqual(train.SLOTS,WIDTH)
            self.assertEqual(rate(1-384/train.SLOTS),.00022)
            raise RuntimeError("stop")
        self.assertEqual(train.SLOTS,384)

    def test_capacity_strictness(self):
        from memory.capacity import check,GIB
        def data(extra,slots=7560,free=20*GIB+1):
            times = [dict(study="long",fit=i,before=0,through=189,completed=189,anchor=6)
                     for i in range(40)]
            times[0]["through"] = times[0]["completed"] = slots-39*189
            return dict(begin_utc="2026-12-22 01:00",end_utc="2026-12-22 03:00",
                        timings=times,slots=slots,slots_per_second=slots/7200,bytes_free=free,
                        extra=extra,seeds=list(range(4101,4107 if extra else 4105)))
        self.assertEqual(len(check(data(True))),6)
        self.assertEqual(len(check(data(False,7559))),4)
        self.assertEqual(len(check(data(False,free=20*GIB))),4)
        with self.assertRaises(AssertionError):
            check(data(True,7559))
