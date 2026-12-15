"""Cross-check the prior leg experiments through Live's independent stepping path."""
import unittest
from walker_select import REFERENCES
from walker_trials import rollout
from meet import create, PilotLane

class PriorLegs(unittest.TestCase):
    def test_same_controller(self):
        for (name,i),(mode,j) in zip(REFERENCES[2:],[("Legs",2),("Partner",1),("Partner",2)]):
            row=rollout((name,i,81001))
            lane=PilotLane(create(mode,81001,False,20),("initial","half","final")[j])
            for t in range(2500):
                lane.step(t)
            assert lane.x==row["metres"] and lane.e.t*.008==row["seconds"]
            assert lane.fallen==(not row["finish"])
            lane.close()
