import unittest
import numpy as np
from refinement.evaluation import records

from . import courses, sim


class FixedRaceTests(unittest.TestCase):
    def test_complete_course_scales_to_every_candidate(self):
        for body,distances in courses.DISTANCES.items():
            for k in range(100):
                for tier in ("ordinary","hard"):
                    template=courses.template(k,tier)
                    for d in distances:
                        sections=courses.sections(template,d)
                        self.assertEqual([(x.law,x.strength) for x in sections],
                                         [(x.law,x.strength) for x in template])
                        self.assertGreaterEqual(sections[0].start,0.099*d)
                        self.assertLessEqual(sections[-1].end,0.901*d)
                        for i,s in enumerate(sections):
                            self.assertEqual(courses.current(sections,(s.start+s.end)/2),i)
                            np.testing.assert_allclose([s.start/d,s.end/d],[template[i].start,template[i].end])

    def test_scaling_keeps_same_reset_and_all_sections_on_finishes(self):
        name="cat-running 67112-T8"
        record=records((name,))[name]
        act=sim.load(record)
        key=courses.SEEDS["calibrate"]
        template=courses.template(key,"ordinary")
        scores=[sim.run(record,act,key,template,d,40) for d in courses.DISTANCES["cat"]]
        self.assertEqual(len({s["start"] for s in scores}),1)
        self.assertTrue(all(r["finish"] and all(r["exposure"]) for r in scores))
        self.assertTrue(all(r["metres"]==r["distance"] for r in scores))
        stopped=sim.run(record,act,key,template,110,.05)
        self.assertFalse(stopped["finish"])
        self.assertFalse(any(stopped["exposure"]))

    def test_native_hurdle_adapters_accept_new_high_reset_keys(self):
        for name in ("Spring","sprint/pace/896"):
            record=records((name,))[name]
            body=record["body"]
            key=courses.SEEDS["calibrate"]
            row=sim.jump(record,sim.load(record),key,courses.hurdles(key,body,"ordinary"),
                         courses.HURDLE_CAPS[body][-1])
            self.assertEqual(row["distance"],courses.HURDLE_LINE[body])
            self.assertEqual(len(row["layout"]),3 if body=="biped" else 7)
            self.assertTrue(row["finish"] or row["failure"])
