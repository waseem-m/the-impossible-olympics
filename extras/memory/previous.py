"""Did an earlier Academy lesson end while students were still improving?"""
from argparse import ArgumentParser
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from academy.analysis import estimate, save
from academy.environment import HOME
from academy.examine import SEEDS
from academy.timetable import PREP

OUT = Path(__file__).parent / "evidence/earlier-lessons.csv"


def endings():
    rows = {}
    with (HOME/"evidence/summary/cells.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"]=="academy" and r["skill"] in dict(PREP):
                item = rows.setdefault((r["skill"],int(r["unit"])),{})
                assert int(r["n"])==24 and int(r["seed"]) not in item
                item[int(r["seed"])] = int(r["pass"])
    table,start = [],0
    for task,duration in PREP:
        end = start+duration
        checks = sorted(u for s,u in rows if s==task and start<=u<=end)
        assert checks[0]==start and checks[-1]==end
        def data(unit):
            return np.asarray([rows[task,unit][s] for s in SEEDS])
        x,y = data(checks[-2]),data(end)
        table.append(dict(skill=task,start=start,prior=checks[-2],end=end,
                          units=end-checks[-2],students=len(SEEDS),starts=len(SEEDS)*24,
                          passes_at_start=data(start).sum(),passes_before=x.sum(),passes_end=y.sum(),
                          mastered=(y>=18).sum(),**estimate((y-x)/24)))
        start = end
    return table


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--write",action="store_true")
    a = p.parse_args()
    if a.write:
        save(OUT,endings())
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"lesson.csv"
        save(path,endings())
        assert path.read_bytes()==OUT.read_bytes()
    print(OUT.read_text())
