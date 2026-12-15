"""Probe the dependence on the explicit current-world indicators at locked endpoints."""
import argparse
from multiprocessing import get_context
import numpy as np

from actors import actor
from arena import Race, script
from batch import location,dump,records
from protocol import check,DATA,SEEDS,CAMPS
from results import table,reduce_rows,profile


def one(seed):
    folder=DATA/"gauges"
    file=folder/f"{seed}.csv"
    if file.exists():
        return
    e,f=Race(),Race()
    rows=[]
    for camp in CAMPS:
        pi=actor(location("study",seed,camp)/"1024.pt")
        for x in (1,2,3):
            for key in range(88101,88113):
                tape=script(0,x,60,160)
                p,q=[env.reset(seed=key,options=dict(tape=tape))[0] for env in (e,f)]
                for i in range(256):
                    if i<=60 or camp=="Blitz":
                        np.testing.assert_array_equal(e.data.qpos,f.data.qpos)
                        np.testing.assert_array_equal(e.data.qvel,f.data.qvel)
                    q[17:20]=0.
                    u,v=pi(p),pi(q)
                    if i<60 or camp=="Blitz":
                        np.testing.assert_array_equal(u,v)
                    if i==60:
                        impulse=float(np.mean(np.abs(u-v)))
                    p,*_=e.step(u)
                    q,*_=f.step(v)
                live,masked=e.last[2],f.last[2]
                if camp=="Blitz":
                    assert live==masked and impulse==0
                rows.append(dict(seed=seed,camp=camp,key=key,world=x,response=impulse,
                                 live=live,masked=masked,gain=live-masked))
    e.close()
    f.close()
    dump(file,rows)
    print("gauge check",seed,len(rows),flush=True)


def main(jobs):
    check()
    (DATA/"gauges").mkdir(exist_ok=True)
    with get_context("fork").Pool(jobs) as pool:
        pool.map(one,SEEDS["study"])
    rows=[r for s in SEEDS["study"] for r in records(DATA/"gauges"/f"{s}.csv")]
    assert len(rows)==8*3*3*12
    cols=["live","masked","gain","response"]
    seed=table("gauge_seed",reduce_rows(rows+[{**r,"world":"all"} for r in rows],
                                        ["seed","camp","world"],cols))
    table("gauge_means",reduce_rows(seed,["camp","world"],cols))
    table("gauge_ranges",profile(seed,["camp","world"],cols))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=4)
    main(p.parse_args().j)
