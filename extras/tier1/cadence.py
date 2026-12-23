"""Exercise the genuine local race loop headlessly on separate demonstration keys."""
import json
from time import monotonic, sleep
import numpy as np
from tier1.classroom import Studio, Screen, ticket, layers
from tier1.portable import FIRST


def check(screen,body,game,event,slot):
    ui=Studio(ticket(body,game,event,key=FIRST+slot))
    screen.show(ui.frame())
    ui.key("space")
    ui.tick(2.25)
    assert ui.state=="race"
    costs=[]
    start=last=monotonic()
    visited=set()
    while ui.state!="result":
        q=monotonic()
        if game=="schools":
            for cut,action in [(1.9,"m"),(3.9,"i"),(5.9,"0")]:
                if ui.elapsed>=1000*cut and action not in visited:
                    ui.key(action)
                    visited.add(action)
        ui.tick(min(.12,q-last))
        last=q
        screen.show(ui.frame())
        costs.append(monotonic()-q)
        sleep(max(.001,.02-costs[-1]))
        assert q-start < ui.t.end/1000+12
    elapsed=monotonic()-start
    sim=ui.race.end/1000
    if game=="schools":
        assert len(visited)==3
    ui.race.certify()
    print(json.dumps(dict(body=body,game=game,key=ui.t.key,seconds=round(sim,3),
                          wall=round(elapsed,3),fps=round(len(costs)/elapsed,1),
                          median_ms=round(1000*float(np.median(costs)),2),
                          p95_ms=round(1000*float(np.percentile(costs,95)),2),
                          drift=round(elapsed-sim,3))),flush=True)


if __name__=="__main__":
    for i in range(5):
        layers(i)
    screen=Screen()
    try:
        check(screen,"cat","schools","moon_ice",1)
        check(screen,"biped","jump","opponent",2)
        check(screen,"cat","timing","attack_to_ice",3)
    finally:
        screen.close()
