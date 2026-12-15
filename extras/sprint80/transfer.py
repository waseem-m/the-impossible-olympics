"""Exploratory sensor disruption and spacing tests. Same runner per group."""
import csv
from multiprocessing import get_context
import numpy as np
from sprint80.race import ROOT, layout, Lane, runner


class Delayed(Lane):
    def obs(self):
        if self.next < len(self.bars):
            x,h=self.bars[self.next]
            # The height residual is zero until 2.4 m before the bar.
            self.readings[self.next]=40 if x-self.x>2.4 else round(100*h)
        return super().obs()


def task(job):
    name,key,condition=job
    e=Delayed() if condition=="late" else Lane()
    h=layout(key,"wide")
    reading=h.copy()
    positions=None
    if condition=="shuffled":
        reading=np.roll(h,1+(key%6)).tolist()
    if condition=="noisy":
        reading=np.clip(np.array(h)+np.random.default_rng([882,key]).choice([-5,5],7),5,47).tolist()
    if condition=="short-first":
        positions=[10,18,30,38,50,58,70]
    if condition=="long-first":
        positions=[10,22,30,42,50,62,70]
    if condition=="constant":
        reading=[40]*7
    a=e.start(key,h,reading,positions=positions)
    act=runner(name)
    while not e.stop:
        a=e.step(act(a))[0]
    result=e.verdict()
    return [name,key,condition,result["time"],result["reason"],result["jumps"]]


if __name__=="__main__":
    jobs=[(n,k,c) for k in range(256000,256040)
          for n in ["vault",*[f"confirm/{a}-true-{s}/64.pt" for a in ("fast","win") for s in range(701,709)]]
          for c in ("true","constant","shuffled","late","noisy","short-first","long-first")]
    with (ROOT/"transfer.csv").open("x") as f,get_context("fork").Pool(5) as p:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("name,key,condition,time,reason,jumps".split(","))
        for i,row in enumerate(p.imap(task,jobs,chunksize=3),1):
            w.writerow(row)
            if i%500==0:
                print(i,len(jobs),flush=True)
    print("complete",len(jobs))
