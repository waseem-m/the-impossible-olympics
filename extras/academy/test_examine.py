import unittest
import numpy as np
from academy.examine import roster,menu,EXAMS,CURVE,PROBE,PASSKEYS,NOVEL,ARMS,SHIFT,SEEDS,passage
from academy.timetable import plan,ends,PREP,GRAD
from academy.replay import diagnosis


class Coverage(unittest.TestCase):
    def test_matrix(self):
        self.assertFalse(set(PASSKEYS)&set(NOVEL))
        for keys in (PASSKEYS,PROBE,NOVEL):
            self.assertEqual([sum(k%6==j for k in keys) for j in range(6)],[len(keys)//6]*6)
        for seed in SEEDS:
            jobs = list(roster("confirm",seed,256))
            self.assertEqual(len(jobs),len(set(jobs)))
            for name in ARMS:
                m = menu(name,seed)
                for u in CURVE:
                    for t in EXAMS:
                        self.assertTrue(set(PROBE)<=set(m[u,t]))
                for t in SHIFT:
                    self.assertEqual(m[128,t],NOVEL)
                for u in (64,128):
                    self.assertEqual(m[u,"race"],PASSKEYS)
            for name,stages in (("academy",PREP),("revisit",GRAD)):
                for t,u in ends(stages).items():
                    self.assertEqual(menu(name,seed)[u,t],PROBE)

    def test_retests(self):
        for seed in SEEDS:
            m = menu("revisit",seed)
            for u in range(52,128,10):
                for task in plan("revisit",seed)[u:u+2]+["race"]:
                    self.assertEqual(set(m[u,task]) & set(m[u+2,task]),set(PROBE))

    def test_missing_exit_kept(self):
        q = np.zeros((701,9))
        q[:,0] = np.arange(701)*.009
        self.assertEqual(passage(q,{"x":6.}), (4.5045,4.5045,None))
        self.assertEqual(passage(q,{"x":12.}), (None,None,None))

    def test_station_diagnosis_uses_unrounded_motion(self):
        q = np.zeros((1501,9))
        r = dict(skill="up",status="miss",rest=1,jumps=0)
        self.assertEqual(diagnosis(r,q),"Jump missed")
        r["rest"] = 0
        q[-1,2] = .45
        self.assertEqual(diagnosis(r,q),"Tilting")
        q[-1,0] = .0321
        self.assertEqual(diagnosis(r,q),"Still moving")
        q[-1,0] = -.60
        self.assertEqual(diagnosis(r,q),"Left zone")
        self.assertEqual(diagnosis(dict(r,status="fall"),q[:100]),"")
        self.assertEqual(diagnosis(dict(r,skill="run"),q),"")


if __name__=="__main__":
    unittest.main()
