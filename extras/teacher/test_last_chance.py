import unittest

from teacher import last_bar as b, last_chance as z


class RescueExam(unittest.TestCase):
    def test_legal_priority(self):
        fail = dict(stop=3000,prefix=2,success=0)
        early = dict(stop=3252,prefix=3,success=1)
        late = dict(stop=3253,prefix=3,success=1)
        self.assertEqual(z.grade(fail,fail),"both_failed")
        self.assertEqual(z.grade(early,late),"win")
        self.assertEqual(z.grade(late,early),"loss")
        self.assertEqual(z.grade(late,fail),"win")
        self.assertEqual(z.grade(fail,early),"loss")
        self.assertEqual(z.grade(late,late),"tie")

    def test_frozen_menu(self):
        for fitted in (True,False):
            sel = dict(checkpoint="768",fixed="0",exchange="650-to-0",fit=fitted)
            opts = z.options(sel)
            self.assertEqual(len(opts),11 if fitted else 7)
            rows = []
            for task in b.r.TASKS:
                for key in b.TEST:
                    for m in opts:
                        ok = m in ("fixed-fit","commands")
                        rows.append(dict(skill=task,key=key,method=m,stop=3000,prefix=3 if ok else 1,
                                         status="pass" if ok else "fall",success=int(ok),
                                         hit=-1,fall=-1 if ok else 3000,sweep="separated" if ok else ""))
            result = z.tables(rows,sel)
            promoted = {r["method"] for r in result["followup"] if r["advance"]}
            self.assertEqual(promoted,{"fixed-fit","commands"} if fitted else {"commands"})
            with self.assertRaises(AssertionError):
                z.tables(rows[1:],sel)
