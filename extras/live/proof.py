"""Inspect the broadcast on genuine early checkpoints before selection."""
import cv2 as cv
import numpy as np
from practice import ROOT
from extra_meet import entrant,Ticket,Race
from extra_screen import Field

EXAMPLES={
 'cat':[("Blitz","Earth","Blitz"),("Radar","Range","adaptive1/jump/320"),("Vault","Hurdles","high1/spring/448")],
 'walk':[("Stride","Flat","Walker"),("Radar","Range","adaptive1/long/240"),("Skipper","Hurdles","high1/rise/512")],
 'pool':[("Root","Point reward","Root"),("Current","Body reward","COM"),("Surge","Specialist","swim1/lane/640")],
 'physics':[("Stride","Flat","Walker"),("Relay","More practice","physics2/context/256"),("Shift","World changes","physics2/balance/640")]}

def rows(ticket):
    return [entrant(a,b,ticket.task,s) for a,b,s in EXAMPLES[ticket.task]]


if __name__=="__main__":
    shots=[]
    for ev,time in (("cat",3.44),("walk",3.1),("pool",13.),("moon",6.2),("ice",8.3),("leg",5.35)):
        t=Ticket(event=ev,key=90104 if ev=="cat" else 90103)
        race=Race(t,rows(t))
        race.advance(time)
        f=Field()
        frame=f.paint(race,film=True)
        cv.imwrite(str(ROOT/f"logs/frame-{ev}.jpg"),frame)
        shots.append(cv.resize(frame,(768,432),interpolation=cv.INTER_AREA))
        race.close()
    cv.imwrite(str(ROOT/"logs/first-sheet.jpg"),np.vstack([np.hstack(shots[i:i+2]) for i in (0,2,4)]))

