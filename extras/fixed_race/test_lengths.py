import unittest

import numpy as np
from fixed_race import courses, lengths, sim
from refinement.evaluation import records


class LengthTests(unittest.TestCase):
    def test_extended_running_adds_independent_sections_at_native_scale(self):
        for group in (("cat","running"),("biped","running")):
            shorter,longer=lengths.PRIMARY[group],lengths.EXTENDED[group]
            for key in range(24):
                for tier in ("ordinary","hard"):
                    a=courses.sections(lengths.running(key,tier,False,None,None,1),shorter.line)
                    b=courses.sections(lengths.running(key,tier,False,None,None,2),longer.line)
                    self.assertEqual(b[:len(a)],a)
                    self.assertGreater(len(b),len(a))
                    self.assertTrue(all(s.start>shorter.line for s in b[len(a):]))
                    self.assertTrue(all(.10*shorter.line-1e-8<=s.end-s.start<=.20*shorter.line+1e-8 for s in b))

    def test_extended_hurdles_keep_first_course_and_obstacle_gap(self):
        for body,count,gap in (("cat",14,10.),("biped",6,7.)):
            for key in range(24):
                a=lengths.hurdles(key,body,"hard",False,None,None,1)
                b=lengths.hurdles(key,body,"hard",False,None,None,2)
                self.assertEqual(b[:len(a)],a)
                self.assertEqual(len(b),count)
                self.assertEqual(b[len(a)][0]-b[len(a)-1][0],gap)
                self.assertGreaterEqual(min(np.diff([x for x,h in b])),5.75)

    def test_solver_checks_all_extended_cat_bars_before_finish(self):
        name="sprint/pace/896"
        record=records((name,))[name]
        key=1722000000
        cfg=lengths.EXTENDED["cat","hurdles"]
        row=sim.jump(record,sim.load(record),key,lengths.hurdles(key,"cat","ordinary",False,None,None,2),
                     cfg.cap,line=cfg.line)
        self.assertTrue(row["finish"])
        self.assertEqual(row["prefix"],14)
        self.assertGreater(row["time"],30)

    def test_solver_reaches_second_biped_hurdle_module(self):
        name="horizon/wide/1536"
        record=records((name,))[name]
        key=1722000000
        cfg=lengths.EXTENDED["biped","hurdles"]
        row=sim.jump(record,sim.load(record),key,lengths.hurdles(key,"biped","ordinary",False,None,None,2),
                     cfg.cap,line=cfg.line)
        self.assertGreater(row["prefix"],3)
        self.assertEqual(row["distance"],48)
