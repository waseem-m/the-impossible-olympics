"""1920 by 1080 common-scale camera with a labelled secondary lens."""
from math import floor,ceil
import numpy as np
import cv2 as cv
from extra_meet import CARDS,TERRAIN,LEVELS
from track import backdrop,race_camera,BASES,TOP,LANE,fall_position
from lens_extra import (typefit as txt,chip,marque,athlete,draw_bar,layers,tile,colors,ink,
                        MINT,RED,LIME,COLD,CHARCOAL,navy,NIGHT,white,gold,point,slash,poly,AA)

HEIGHT={"middle":"18–30 cm","high":"30–42 cm","varied":"10–42 cm","low":"5–12 cm","tower":"45–55 cm"}
PROMPTS={
    "cat":("Seven hurdles. Six motors.","Can the cat jump cleanly and land on its feet?"),
    "walk":("Mind the back foot.","The torso can pass a hurdle while the trailing foot still catches it."),
    "pool":("Can you spot the shortcut?","The gold cross marks the centre of mass. That's where we measure distance."),
    "moon":("The lights are on. Gravity is low.","At the change, gravity drops to 25%. Watch the next landing."),
    "ice":("Running on five percent.","Only 5% of the usual grip remains. Can they stay upright?"),
    "leg":("One leg goes on strike.","The three left motors deliver 35% of the command until power returns."),
    "mix":("From the Moon to the rink.","Four equal legs. Earth, low gravity, slippery ground and back to Earth."),
    "earth":("The home stretch.","No changes. Check what each specialist gives up on Earth.")}
SHORT={"cat":"Cats","walk":"Bipeds","pool":"Pool","moon":"Moon","ice":"Ice","leg":"Drive","mix":"Medley","earth":"Earth"}


def concept_free(im,k,cam):
    # Cover the concept title with broadcast art at all pan positions.
    tile(im[:340],layers(k)[0],float(np.clip(25+cam*.24,24,56)))


def clock(im,ticket,t,w,manual,sub=""):
    s=ticket.name
    if ticket.task=="physics":
        s="BIPED    /    "+s
    elif ticket.lab:
        s="HEIGHT TEST    /    "+("CAT" if ticket.task=="cat" else "BIPED")
    marque(im,s)
    slash(im,1478,-2,570,113,gold,57)
    slash(im,1486,-2,570,108,navy,55)
    txt(im,f"{t:05.2f}",1760,50,56,white,1,"BlackItalic")
    txt(im,f"/ {ticket.seconds} s",1868,57,26,COLD,1,"BlackItalic")
    sub=sub or f"PRACTICE    /    {ticket.key:05d}"
    chip(im,sub,1501,108,423,gold,navy,22)
    if ticket.task=="physics":
        mark=("MANUAL   /   " if manual else "")+TERRAIN[w].upper()
    elif ticket.task=="pool":
        mark="WHOLE-BODY DISTANCE"
    elif ticket.lab:
        mark=f"BAR {ticket.bar}    /    "+("","TRUE READINGS","HEIGHTS SWAPPED","40 CM")[ticket.lab]
    else:
        tag="CUSTOM" if ticket.layout else HEIGHT[ticket.height]
        mark=f"{7*ticket.seconds//20} BARS    /    {tag}"
    if ticket.first_x is not None:
        mark+=f"    /    FIRST AT {ticket.first_x:g} m"
    chip(im,mark,903,23,482,white if not w else gold,navy,25)


def distance_decision(frames,scores):
    """Explain a close finish only when distance really broke the tie."""
    i,j=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)[:2]
    a,b=scores[i],scores[j]
    gap=round(100*(a[-1]-b[-1]))
    if a[:-1]!=b[:-1] or not (a[0] and a[2] and 0<gap<=100):
        return ""
    return (f"Both made {a[0]} verified jump"+("s" if a[0]!=1 else "")+
            f".   {frames[i].lane.name} edged {frames[j].lane.name} by {gap} cm on distance.")


def header(im,ticket,frames,phase,lap):
    headline,caption=PROMPTS[ticket.event]
    if ticket.event=="cat" and ticket.height!="high":
        headline="How high is too high?"
    if ticket.lab==1:
        headline,caption="One athlete. Three heights.",f"Same policy, same start. Only hurdle {ticket.bar} changes."
    elif ticket.lab==2:
        headline,caption="Can you fool a hurdler?",f"At hurdle {ticket.bar} we swap the 12 and 40 cm readings. All three barriers are solid."
    elif ticket.lab==3:
        headline,caption="One hurdle, three readings",f"Hurdle {ticket.bar} is 40 cm tall in all lanes. Only the number shown to the policy changes."
    elif ticket.layout:
        headline="The audience course"
        caption="Heights in cm     /     "+"     ·     ".join(str(h) for h in ticket.layout)
        if ticket.seconds>20:
            caption+="     /     repeat"
    elif ticket.bars and ticket.seconds!=20:
        headline="The long course"
    if phase=="ready" and ticket.task=="physics" and ticket.event!="earth":
        announced=[f.lane.name for f in frames if f.lane.cfg.get("alert") and not f.lane.cfg.get("disabled_warning")]
        if announced:
            caption=" + ".join(announced)+" get"+("s" if len(announced)==1 else "")+" a two-second warning of scheduled changes."
    if phase=="results":
        if ticket.lab:
            headline="One runner, three readings"
            words=[]
            for frame in frames:
                l=frame.lane
                b=l.detail[ticket.bar-1]
                result=("jump" if b["jump"] else "hit" if b["hit"]>=0 else
                        "clean pass" if b["clean"] else "no pass")
                words.append(f"Read {round(ticket.options(l.i)['cue']*100)} cm   {result}")
            caption="        /        ".join(words)
        else:
            if ticket.bars:
                scores=[(f.lane.info["jumps"],f.lane.info["clean"],int(not f.fallen),round(f.x,2)) for f in frames]
                caption=distance_decision(frames,scores) or "Verified jumps first, then clean passes, finishing upright and distance."
            elif ticket.task=="pool":
                scores=[(round(f.x,2),) for f in frames]
                caption="Travel of the whole body, measured at its centre of mass."
            else:
                scores=[(int(not f.fallen),round(f.x,2)) for f in frames]
                caption="Finishers rank first. Within each group, distance decides."
            leaders=[f.lane.name for f,z in zip(frames,scores) if z==max(scores)]
            if ticket.bars and not any(q[0] for q in scores):
                headline="No verified jumps"
            elif ticket.task=="physics" and all(f.fallen for f in frames):
                headline="All three fell"
            else:
                headline=("Joint lead   /   " if len(leaders)>1 else "First place   /   ")+" + ".join(leaders)
    slash(im,235,181,1450,154,navy,65)
    slash(im,234,181,50,154,gold,23)
    txt(im,headline,960,232,50,white,.5,"BlackItalic",1320)
    txt(im,caption,960,292,28,COLD,.5,"Heavy",1290)


def name_box(im,f,phase):
    lane=f.lane
    i=lane.i
    color=colors[i]
    y=TOP+LANE*i+14
    left=-48
    slash(im,left,y,354,153,navy,32)
    slash(im,275,y,29,153,color,27)
    txt(im,lane.name.upper(),25,y+33,33,color,face="BlackItalic",width=244)
    if phase=="ready":
        txt(im,lane.tag,25,y+91,25,white,face="Heavy",width=243)
        txt(im,"LANE   "+str(i+1),25,y+126,17,COLD)
        return
    txt(im,f"{f.x:.2f} m",25,y+81,30,white,face="BlackItalic",width=210)
    if lane.ticket.lab and phase=="results":
        b=lane.detail[lane.ticket.bar-1]
        extra=f"{b['flight']:.2f} s in flight" if b["jump"] else f"Hit bar {lane.ticket.bar}" if b["hit"]>=0 else "No jump"
    elif lane.ticket.bars and phase=="results":
        a=lane.info
        extra=f"{a['jumps']} jumps   /   {a['clean']} clean"
        if f.fallen:
            extra=f"{a['jumps']} jumps   /   fell {a['seconds']:.1f} s"
    elif f.fallen:
        extra=f"Fell at {lane.e.t*lane.e.dt:.2f} s"
    elif lane.ticket.lab:
        extra=lane.tag
    elif lane.ticket.bars:
        extra=f"{f.clean} clean    /    {len(f.hits)} hit"
    elif lane.pool and phase=="results":
        extra=f"Drift   {lane.info['drift']:+.2f} m"
    elif lane.pool:
        extra=f"{f.speed:.2f} m/s"
    elif phase=="results":
        extra=f"{f.changes} lead changes"
    else:
        extra=f"{f.speed:.1f} m/s   /   {f.changes} leads"
    txt(im,extra,25,y+125,22,RED if f.fallen else COLD,face="Heavy",width=235)


def footer(im,ticket,frames,phase,film,speed,sub):
    im[978:]=navy
    if film:
        lead="DEVELOPMENT"
        if phase=="ready":
            msg="Three independent simulations, synchronized to one clock."
        elif phase=="results":
            msg=("Each jump needs a flight, a clean pass and an upright landing." if ticket.bars else
                 "A single reference point can overstate a swimmer’s progress." if ticket.task=="pool" else
                 "A fall stops the lane. Each result comes from one start.")
        elif ticket.lab:
            msg=f"Same controller in every lane. Watch bar {ticket.bar}."
        elif ticket.bars:
            msg="Stay airborne across the bar, avoid contact and land upright."
        elif ticket.task=="pool":
            msg="Gold marks the centre of mass. The white ring tracks Point’s reference position."
        elif ticket.event=="earth":
            msg="All three run the same Earth course. A fall ends that lane."
        elif ticket.event=="mix":
            msg="Earth     /     25% gravity     /     5% grip     /     Earth"
        else:
            msg=f"Change at {ticket.seconds*.25:g} s. Earth returns at {ticket.seconds*.60:g} s."
        msg=sub or msg
    else:
        lead="LIVE" if phase=="race" else phase.upper()
        if phase in ("ready","results"):
            msg="Space   Start     ← →   Event     [ ]   Time     S   Seed     ?   Help"
            if phase=="results":
                msg=("R   Replay     J   Review attempts     Z   Lens     N   New start     ?   Help" if ticket.bars else
                     "R   Replay     N   New start     ← →   Event      ?   Help")
            elif ticket.lab:
                msg="Space   Start     ↑ ↓   Middle lane     B   Choose bar     V   Test     H   Course     ?   Help"
            elif ticket.bars:
                msg="Space   Start     ← →   Event     H   Height     C   Design     V   Lab     ?   Help"
        elif phase=="count":
            msg="Space   Skip the countdown      Esc   Return"
        elif ticket.task=="physics":
            msg="0   Earth     1   Moon     2   Ice     3   Leg     A   Auto     Space   Pause     ?   Help"
        else:
            msg="Space   Pause     T   Slow motion     Z   Lens     Esc   Return     ?   Help"
        if speed<1:
            lead="¼ SPEED"
        msg=sub or msg
    slash(im,32,1001,303,57,gold,22)
    txt(im,lead,182,1029,25,navy,.5,"BlackItalic",244)
    txt(im,msg,368,1030,30,white,face="Heavy",width=1498)


def lens(im,f,t,world):
    l=f.lane
    if f.fallen or l.pool:
        return
    i=l.i
    corner=im[158:381,1315:1904]
    corner[:]=navy
    box=corner[4:-5,5:-5]
    box[:]=NIGHT
    s=min(95,158/max(1.1,float(f.pose[:,:,1].max())+.20))
    y=188
    xc=260
    offset=xc-f.x*s
    cv.line(box,(0,y+1),(578,y+1),COLD,2,AA)
    for j in range(floor(f.x-4),ceil(f.x+4)):
        x=round(offset+j*s)
        cv.line(box,(x,y+1),(x,y+10),white,1,AA)
    athlete(box,l.ticket.task,f.pose*[s,-s]+[offset,y],colors[i],s,xc,y,t,world==3)
    for k,(bx,h) in enumerate(l.mask):
        x=offset+bx*s
        if -12<x<586:
            draw_bar(box,x,y,h,s,"hit" if k in f.hits else "clear" if k in f.passed else None)
    txt(box,"LENS    /    "+l.name.upper(),18,22,18,colors[i],face="BlackItalic",width=270)
    if l.mask:
        gap=max(0.,float(np.min(f.pose[:,:,1].min(axis=1)-l.e.radii)))
        txt(box,f"FLOOR GAP   {round(gap*100)} cm",554,22,20,MINT if gap>.015 else COLD,1,"BlackItalic",242)
        # A side scale uses metres with the exact horizontal magnification.
        for cm in range(0,101,20):
            yy=round(y-s*cm/100.)
            cv.line(box,(10,yy),(23 if cm%40==0 else 16,yy),COLD,2,AA)
        txt(box,"1 m",28,round(y-s),15,COLD)
    else:
        txt(box,f"{f.speed:.2f} m/s",558,22,19,white,1)
    corner[-5:]=colors[i]


def finish_lens(im,frames,t):
    # Keep the original lane order as the measured positions cross.
    # All bounds and world positions come from the two current poses.
    a,b=sorted(frames,key=lambda f:f.x,reverse=True)[:2]
    if a.x-b.x>2.25 or min(a.clean,b.clean)<5:
        return False
    frame=im[158:381,1315:1904]
    frame[:]=navy
    box=frame[4:-5,5:-5]
    box[:]=NIGHT
    mid=(a.x+b.x)/2
    s=min(82.,65./max(1.,max(float(f.pose[:,:,1].max()) for f in (a,b))+.18))
    xc=338
    for x in range(floor(mid-5),ceil(mid+6)):
        k=round(xc+(x-mid)*s)
        if 136<k<574:
            cv.line(box,(k,37),(k,202),ink("204163"),1,AA)
    for v in range(37,200,10):
        cv.line(box,(xc,v),(xc,v+4),gold,1,AA)
    txt(box,"DISTANCE LENS",16,19,18,white,face="BlackItalic")
    gap=abs(round(a.x*100)-round(b.x*100))
    txt(box,f"GAP   {gap} cm",559,19,19,gold,1,"BlackItalic",235)
    for ground,f in zip((109,195),sorted((a,b),key=lambda f:f.lane.i)):
        lane=f.lane
        x=xc+(f.x-mid)*s
        col=colors[lane.i]
        cv.line(box,(140,ground),(576,ground),white,1,AA)
        points=f.pose*[s,-s]+[xc-mid*s,ground]
        athlete(box,"cat",points,col,s,base=ground,root=x,t=t)
        for j,(bx,h) in enumerate(lane.mask):
            px=xc+(bx-mid)*s
            if 146<px<575:
                draw_bar(box,px,ground,h,s,"hit" if j in f.hits else "clear" if j in f.passed else None)
        cv.drawMarker(box,(round(x),ground+5),col,cv.MARKER_DIAMOND,10,2,AA)
        txt(box,lane.name.upper(),18,ground-37,20,col,face="BlackItalic",width=112)
        txt(box,f"{f.x:.2f} m",18,ground-12,19,white,face="Heavy")
    return True


def pool_card(im,f):
    l=f.lane
    root=l.q[f.j][0]-l.q[0][0]
    x,y=1342,175
    slash(im,x,y,558,193,navy,33)
    slash(im,x+33,y+7,438,4,colors[0],1)
    txt(im,"POINT    /    TWO MEASURES",x+51,y+41,24,colors[0],face="BlackItalic")
    txt(im,"Root position",x+49,y+94,25,COLD,face="Heavy")
    txt(im,f"{root:.2f} m",x+477,y+94,33,white,1.,"BlackItalic")
    txt(im,"Whole body",x+49,y+150,25,COLD,face="Heavy")
    txt(im,f"{f.x:.2f} m",x+477,y+150,33,gold,1.,"BlackItalic")


class Field:
    def __init__(self):
        self.cam=None
        self.scale=None
        self.time=0.

    def paint(self,race,phase="race",t=None,film=False,focus=2,lap=0,sub="",speed=1.,replay=False):
        ticket=race.ticket
        if t is None:
            t=race.clock
        frames=race.frames(t)
        w=race.world_at(t)
        swim=ticket.task=="pool"
        live=[f for f in frames if not f.fallen] or frames
        lo,hi=min(f.x for f in live),max(f.x for f in live)
        dt=max(0.,t-self.time)
        self.time=t
        if swim:
            cap=max(np.ptp(f.pose[:,:,1]) for f in frames)
            s=min(80.,147/(cap+.29),1330/(hi-lo+3.7))
            if self.scale is not None:
                s=min(s,self.scale+25*dt)
            cam=max((1100.-541.)/s,hi+1.75-700/s)
        else:
            cap=max(np.max(f.pose[:,:,1]) for f in live)
            height=min(48.,145/(cap+.25))
            cam,s=race_camera(lo,hi,height,dt,self.cam,self.scale)
        self.cam,self.scale=cam,s
        origin=1100-cam*s
        im=np.empty((1080,1920,3),np.uint8)
        backdrop(im,w,cam,s,t,swim)
        concept_free(im,w,cam)
        if w:
            for i in range(31):
                x=round((98*i+17*t)%1919)
                y=round((751*i+t*18)%330)
                cv.circle(im,(x,y),1 if i%3 else 2,white,-1,AA)
        for i,f in enumerate(frames):
            l=f.lane
            y=BASES[i]
            x=origin+f.x*s
            if not swim:
                for k,(bx,h) in enumerate(l.mask):
                    xx=origin+bx*s
                    if not 300<xx<1930:
                        continue
                    status="hit" if k in f.hits else "clear" if k in f.passed else None
                    draw_bar(im,xx,y,h,s,status)
                    if (s>=19 or (abs(xx-x)<s*2)) and (abs(xx-x)>1.3*s or (np.max(f.pose[:,:,1])+.4)*s<96):
                        c=RED if status=="hit" else MINT if status=="clear" else gold
                        title="HIT" if status=="hit" else "CLEAN" if status=="clear" else f"{round(h*100)} cm"
                        ymark=y-134
                        if xx>347 and xx<1871:
                            chip(im,title,round(xx)-53,ymark-16,106,c,navy,19)
                            poly(im,[(xx-7,ymark+34),(xx+7,ymark+34),(xx,ymark+42)],c)
                p=f.pose*[s,-s]+[origin,y]
                if f.fallen and (fall_position(p) or p[:,:,1].min()<y-163):
                    chip(im,"FELL",351,y-112,164,RED,navy)
                else:
                    athlete(im,ticket.task,p,colors[i],s,y,x,t,w==3)
                    if w==2 and not f.fallen:
                        for foot in p[[3,6]]:
                            for b in foot:
                                if b[1]>=y-.07*s:
                                    cv.line(im,point((b[0]-12,y-2)),point((b[0],y)),white,2,AA)
            else:
                mid=(np.min(f.pose[:,:,1])+np.max(f.pose[:,:,1]))*.5
                oy=y-71+mid*s
                p=f.pose*[s,-s]+[origin,oy]
                ycm=oy-l.xy[f.j][1]*s
                trail=np.array([[origin+l.xy[j][0]*s,oy-l.xy[j][1]*s]
                                for j in range(max(0,f.j-160),f.j,7)],np.int32)
                if len(trail)>1:
                    cv.polylines(im,[trail.reshape(-1,1,2)],False,white,2,AA)
                # Ripples originate at earlier centre-of-mass positions. Water
                # texture alone is never used to infer the swimmer's speed.
                for age in range(20,min(f.j,250),30):
                    prior=l.xy[f.j-age]
                    rx=round(origin+(prior[0]-.62)*s)
                    ry=round(oy-prior[1]*s+7*np.sin((f.j-age)*.196))
                    if y-149<=ry<=y+3:
                        cv.circle(im,(rx,ry),2+age//48,COLD,1,AA)
                athlete(im,ticket.task,p,colors[i],s,y,(x,ycm),t)
                if i==0:
                    root=origin+(l.q[f.j][0]-l.e.x0)*s
                    root_y=oy-(l.q[f.j][1]-l.e.y0)*s
                    cv.circle(im,point((root,root_y)),9,CHARCOAL,5,AA)
                    cv.circle(im,point((root,root_y)),9,white,2,AA)
                cv.drawMarker(im,point((x,ycm)),CHARCOAL,cv.MARKER_CROSS,22,7,AA)
                cv.drawMarker(im,point((x,ycm)),gold,cv.MARKER_CROSS,22,4,AA)
            name_box(im,f,phase)
        clock(im,ticket,t,w,race.manual_at(t),"REPLAY" if replay else "")
        if phase in ("ready","results"):
            header(im,ticket,frames,phase,lap)
        elif phase=="count":
            digit=str(max(1,int(ceil(lap))))
            cv.circle(im,(960,241),104,navy,-1,AA)
            cv.circle(im,(960,241),99,gold,5,AA)
            txt(im,digit,955,241,129,white,.5,"BlackItalic")
        elif phase=="paused":
            chip(im,"PAUSED",772,173,376,gold,navy,36)
            if focus is not None and not swim:
                lens(im,frames[focus],t,w)
        else:
            if swim:
                pool_card(im,frames[0])
            elif focus is not None:
                target=frames[focus]
                if film and target.fallen:
                    target=max(live,key=lambda f:f.x)
                paired=(film and ticket.task=="cat" and not ticket.lab and t>=ticket.seconds-3
                        and finish_lens(im,frames,t))
                if not paired:
                    lens(im,target,t,w)
            if ticket.task=="physics":
                start=next((a*race.dt for a,z in reversed(race.timeline) if a*race.dt<=t+1.e-8),0.)
                warning=race.warning_at(t)
                if any(a>0 and abs(t-a*race.dt)<1.e-8 for a in race.schedule) and race.world_at(t-1.e-5)!=w:
                    start=t
                if t-start<=1.35 and t>.01 and start>0 and race.world_at(start)==w:
                    txt_bg="BACK ON EARTH" if not w else TERRAIN[w].upper()
                    slash(im,405,178,836,95,navy,38)
                    txt(im,txt_bg,823,227,47,gold,.5,"BlackItalic")
                elif warning:
                    upcoming,left=warning
                    tag="SCHEDULE     /     " if race.manual_at(t) else "NEXT     /     "
                    chip(im,tag+TERRAIN[upcoming].upper()+f"     /     {ceil(left*10)/10:.1f} s",514,189,629,white,navy,25)
        footer(im,ticket,frames,phase,film,speed,sub)
        return im
