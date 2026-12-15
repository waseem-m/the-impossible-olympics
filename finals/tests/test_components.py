import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from learning import run, COMPONENTS
from components import verify_first
from batch import records,instantiate


class ComponentTest(unittest.TestCase):
    def test_shared_and_extremes(self):
        with TemporaryDirectory() as td:
            for name,(epochs,lam) in COMPONENTS.items():
                folder=Path(td)/str(name)
                run(folder,"Jolt",31307,"PPO",.0003,.2 if name=="wide" else .1,1,component=name)
                with np.load(folder/"sample.npz") as s,np.load(Path(td)/"None"/"sample.npz") as b:
                    verify_first(s,b,lam)
                self.assertEqual(int(records(folder/"metrics.csv")[-1]["optimizer"]),12*epochs)
                instantiate(folder,1)
