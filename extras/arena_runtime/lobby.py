"""Race construction and scoreboard. Every card selects a real controller."""
import math
import cv2 as cv
from arena_runtime.race import read_receipt

from arena_runtime.desk import PAGE
from arena_runtime.challenges import heats
from arena_runtime.settings import BOUNDS, LABELS, PRESETS, HEIGHTS, DEFAULT
from arena_runtime.timeline import close_call
from arena_runtime.graphics import (
    AA, white, gold, navy, colors, MINT, RED, COLD, LILAC, PANEL,
    CARD, LIGHT, INK, QUIET, NAMES, SCENES, GAUGE, fill, border, pill, logo, label,
    describe, word, Canvas,
)

DESCRIPTIONS = (
    "Settle a sprint. Can a hurdler beat a specialist on the flat?",
    "Watch for long flights when gravity drops.",
    "Watch the feet when the track loses its grip.",
    "Power drops in the rear motors or left leg.",
    "Gravity, then friction. Can anyone bring it home?",
    "Every bar is solid. A clean jump also needs flight and a stable landing.",
    "The gold cross marks the centre of mass. Forward displacement wins.",
)


def secondary(e):
    if e.age == "Current":
        return e.sense
    return f"{e.age}    /    {e.sense}"


class Lobby(Canvas):
    def panel(self, d, title, prompt, apply="Apply changes", back="Cancel"):
        im = self.begin(SCENES[d.ticket.event])
        logo(im,title,"THE IMPOSSIBLE OLYMPICS   /   LIVE ARENA",960,147)
        self.button(back,(1632,43,231,64),"back",bg=navy)
        pill(im,prompt,46,184,1816,69,navy,white,32)
        if apply:
            self.button(apply,(1370,955,492,85),"apply",on=True,accent=gold,size=31,face="BlackItalic")
        return im

    def home(self, d):
        t = d.ticket
        im = self.begin(SCENES[t.event])
        logo(im,"LIVE ARENA")
        pill(im,"DEVELOPMENT EXHIBITION",846,37,318,58,navy,MINT,20)
        self.button("Q    Challenges",(1179,37,206,58),"challenges",bg=navy,c=gold,size=23)
        self.button("Race history",(1400,37,222,58),"history",bg=navy,size=23)
        self.button("How to play",(1637,37,224,58),"help",bg=navy,size=23)
        for j, (name, title) in enumerate(zip(PRESETS, LABELS,strict=True)):
            self.button(title,(55+260*j,202,249,76),"event",name,on=t.event==name,
                        bg=navy,accent=gold if name == t.event else None,size=26,face="BlackItalic")
        label(im,"STARTING LINE",57,344,39,white,face="BlackItalic")
        label(im,f"{len(d.registry.compatible(t.pool))} compatible entries",405,347,23,COLD)
        self.button("Suggested field",(748,316,229,52),"lineup",size=22)
        self.button("Surprise me",(992,316,216,52),"surprise",size=22,c=MINT)
        for i,c in enumerate(colors):
            x = 55+389*i
            box = x,393,374,330
            bg = CARD if i < len(t.names) else PANEL
            if i <= len(t.names) and self.region(box,"select",i):
                bg = LIGHT
                border(im,*box,c,4)
            fill(im,*box,bg)
            fill(im,x,393,374,7,c)
            label(im,f"0{i+1}",x+22,436,33,c,face="BlackItalic")
            if i >= len(t.names):
                label(im,"+  Add athlete" if i == len(t.names) else "Spare lane",
                      x+187,565,29,c if i == len(t.names) else QUIET,.5)
                continue
            e = d.registry[t.names[i]]
            label(im,NAMES[e.body],x+346,436,22,COLD,1.)
            self.icon(e.body,x+187,532,86 if e.body=="walk" else 83,c)
            label(im,e.title,x+187,630,37,c,.5,"BlackItalic",340)
            label(im,secondary(e),x+187,685,22,white,.5,"Bold",335)
            self.button("Our pick" if d.vote == i else f"Vote  {i+1}",
                        (x,733,374,55),"vote",i,on=d.vote==i,accent=c,c=c,size=24)
        label(im,"Select a card to change athlete or checkpoint. Pick a lane before the start.",
              54,830,24,COLD,face="Bold",width=1140)
        label(im,"RACE RULES",1254,344,39,white,face="BlackItalic")
        self.button("–",(1254,395,70,66),"duration",-1,size=34)
        self.button("+",(1794,395,70,66),"duration",1,size=34)
        label(im,f"{t.seconds} seconds",1559,426,35,white,.5,"BlackItalic")
        self.button(f"Start   {t.key:08d}",(1254,480,418,65),"key",c=COLD)
        self.button("Randomize",(1684,480,180,65),"random",size=23,c=gold)
        self.button("Physics",(1254,565,209,65),"power")
        self.button("Schedule",(1475,565,198,65),"sequence")
        self.button("Hurdles",(1685,565,179,65),"grid",on=t.hurdles,disabled=t.pool)
        fill(im,1254,650,610,138,PANEL)
        label(im,"At the gun",1277,685,21,QUIET)
        label(im,describe(t.physics,t.pool,True),1843,685,25,MINT,1.,"Black",392)
        cues = len(t.schedule()) - 1
        bars = f"   /   {len(t.course())} bars" if t.hurdles else ""
        label(im,f"{cues} scheduled change{'s' if cues!=1 else ''}"+bars,1277,745,25,white)
        label(im,"Live changes are available throughout.",1255,830,24,COLD,face="Bold")
        fill(im,0,878,1920,202,PANEL)
        name = "CUSTOM RACE" if t.plan else t.title.upper()
        prompt = ("Your schedule replaces the event preset. Changes affect every active lane."
                  if t.plan else DESCRIPTIONS[PRESETS.index(t.event)])
        if d.challenge and t == d.challenge.ticket:
            name, prompt = d.challenge.title.upper(), d.challenge.question
        label(im,name,56,933,31,gold,face="BlackItalic")
        label(im,prompt,55,991,28,white,face="Bold",width=1185)
        if t.seconds > 20:
            label(im,"Extended clock  /  beyond the usual 20 s training horizon",56,1041,21,COLD)
        else:
            label(im,"Independent MuJoCo lanes    •    F11 fullscreen    •    Space to start",56,1041,21,COLD)
        self.button("START LIVE    ›",(1280,919,584,117),"start",on=True,accent=gold,
                    size=43,face="BlackItalic")
        self.note(d,797)

    def challenges(self, d):
        im = self.panel(d,"PICK A CHALLENGE",
                        "Choose a starting lineup. You can change the field, course or physics before the gun.",None)
        expanded = d.student is None
        cards = d.cards
        if not expanded:
            label(im,"THE ARENA",56,310,36,white,face="BlackItalic")
            label(im,"THE OLYMPIC ACADEMY",979,310,36,gold,face="BlackItalic")
        for i, card in enumerate(cards):
            if expanded:
                col, row, height = i%2, i//2, 329
                y = 294+row*356
            else:
                col, row, height = i//4, i%4, 144
                y = 353+row*163
            x = 55+col*923
            box = x,y,885,height
            hot = card is not None and self.region(box,"load",i)
            color = (MINT if i<4 else gold) if card else QUIET
            fill(im,*box,(LIGHT if hot else CARD) if card else PANEL)
            fill(im,x,y,7,height,color)
            pill(im,str(i+1),x+24,y+16,52,47,color,navy,25)
            if hot:
                border(im,*box,color,3)
            if card is None:
                label(im,heats(d.student)[i-4].title,x+96,y+40,32,QUIET,face="BlackItalic")
                label(im,"This training seed needs additional checkpoints.",x+96,y+95,25,QUIET)
                continue
            t = card.ticket
            label(im,card.title,x+96,y+40,32,white,face="BlackItalic",width=480)
            label(im,t.title.upper(),x+859,y+40,23,color,1.,"BlackItalic",269)
            label(im,card.question,x+96,y+84,26,white,face="Bold",width=763)
            if expanded:
                for j, entrant in enumerate(t.names):
                    xx = x+160+282*j
                    e = d.registry[entrant]
                    self.icon(e.body,xx,y+176,72 if e.body=="walk" else 65,colors[j])
                    label(im,entrant,xx,y+258,25,colors[j],.5,"BlackItalic",255)
                label(im,f"{t.seconds} s    /    Start {t.key}    /    {len(t.schedule())-1} scheduled changes",
                      x+443,y+302,22,COLD,.5)
            else:
                label(im,"    /    ".join(t.names),x+96,y+120,22,COLD,width=760)
        if not expanded:
            y = 842
            fill(im,978,y,885,144,PANEL)
            label(im,f"Training seed    {d.student}",1008,y+42,30,white,face="BlackItalic")
            label(im,"20 s    /    Same start 45330110    /    Exhibition rules",1008,y+103,23,COLD)
            if len(d.cohorts)>1:
                self.button("Previous",(1545,y+16,141,54),"student",-1,size=22)
                self.button("Next",(1697,y+16,141,54),"student",1,size=22)
            else:
                label(im,"Classroom selection",1831,y+42,23,gold,1.)
        tip = "Use keys 1–4 or click a card." if expanded else "Use keys 1–7 or click a card."
        if len(d.cohorts)>1:
            tip += " Left and right select a different training seed."
        label(im,tip+"    Esc keeps the current setup.",960,1034,24,COLD,.5)

    def choose(self, d):
        im = self.panel(d,f"LANE {d.seat+1}    /    CHECKPOINTS",
                        "Type to filter by athlete, sensor or age. Use the arrows to turn the page.",
                        None, "Back")
        fill(im,57,304,658,65,CARD)
        label(im,d.query+"|" if d.query else "Search the roster …",80,335,27,white if d.query else QUIET,
              face="Bold",width=543)
        self.button("Clear",(608,304,107,65),"reset",size=21,c=MINT)
        filters = [("all","All"),("current","Current")]
        if not d.ticket.pool:
            filters += [("cat","Cats"),("walk","Bipeds")]
            if any(e.mode=="academy" for e in d.registry.entries.values()):
                filters += [("academy","Academy")]
        for j,(name,title) in enumerate(filters):
            self.button(title,(742+166*j,304,155,65),"filter",name,on=d.filter==name,size=23)
        self.button("Remove lane",(1604,304,258,65),"pick",None,c=RED,
                    disabled=len(d.ticket.names)==1 or d.seat>=len(d.ticket.names))
        names = d.matches()
        for j, name in enumerate(names[d.page*PAGE:(d.page+1)*PAGE]):
            e = d.registry[name]
            x,y = 57+(j%3)*606, 395+(j//3)*131
            hero = name in d.ticket.names[d.seat:d.seat+1]
            c = colors[d.seat] if hero else COLD
            box = x,y,589,116
            hot = self.region(box,"pick",name)
            fill(im,*box, LIGHT if hot else CARD if hero else PANEL)
            if hero:
                border(im,*box,c,3)
            self.icon(e.body,x+68,y+59,46 if e.body=="walk" else 32,c)
            label(im,name,x+135,y+36,29,white,face="BlackItalic",width=432)
            label(im,secondary(e),x+135,y+81,22,c,face="Bold",width=432)
        if not names:
            label(im,"No matches. Try the All filter or clear your search.",960,635,34,QUIET,.5)
        self.pages(d,len(names),PAGE,"entries")

    def pages(self, d, count, size, unit):
        im = self.im
        n = max(1, math.ceil(count/size))
        label(im,f"{count} {unit}    /    Page {d.page+1} of {n}",56,995,27,COLD)
        self.button("‹   Previous",(1357,954,242,78),"page",-1,disabled=d.page==0)
        self.button("Next   ›",(1618,954,244,78),"page",1,disabled=d.page+1==n)

    def startkey(self, d):
        im = self.panel(d,"START NUMBER","Type up to eight digits to repeat a start, or enter a new one.",
                        "Use this start")
        label(im,"Current start",90,416,28,COLD)
        label(im,f"{d.ticket.key:08d}",90,480,51,white)
        label(im,"New start",90,615,28,COLD)
        label(im,d.digits or "—",90,710,89,gold)
        label(im,"The number sets the initial pose and the seeded bar layout.",91,835,25,COLD,face="Bold")
        for i,key in enumerate("1234567890"):
            self.button(key,(997+(i%3)*279,325+(i//3)*143,257,123),"digit",key,size=46)
        self.button("Delete",(1276,754,536,123),"del",c=RED,size=31)

    def power(self, d):
        live = d.origin == "race"
        im = self.panel(d,"PHYSICS DESK",
                        ("Race paused. Apply to all active lanes, then resume. Use 0 to return to schedule."
                         if live else "Select a preset or set several values together. Click a scale for a precise value."),
                        "Apply to race" if live else "Use settings")
        buttons = [("Normal",DEFAULT)]+[(title,v) for title,v in d.cues if not isinstance(v,int)]
        for i,(title,v) in enumerate(buttons):
            self.button(title,(57+307*i,298,289,62),"preset",v,on=d.power==v,size=26)
        for i,name in enumerate(d.keys):
            y = 463+172*i
            x,w = 592,972
            c = colors[i]
            fill(im,56,y-66,1807,145,PANEL)
            lo,hi = BOUNDS[name]
            val = getattr(d.power,name)
            label(im,GAUGE[name],80,y-16,29,COLD)
            label(im,word(val,name),78,y+37,39,c,face="BlackItalic")
            for j,diff in enumerate((-10,-1,1,10)):
                a = (316,441,1592,1718)[j]
                self.button(f"{diff:+d}",(a,y-31,116,74),"adjust",name,diff,size=29)
            self.region((x,y-36,w,75),"scale",name,lo,hi)
            fill(im,x,y,w,8,LIGHT)
            fill(im,x,y,round((val-lo)/(hi-lo)*w),8,c)
            cx = x+round((val-lo)/(hi-lo)*w)
            cv.circle(im,(cx,y+3),17,white,-1,AA)
            cv.circle(im,(cx,y+3),11,c,-1,AA)
            label(im,word(lo,name),x,y+44,20,QUIET)
            label(im,word(hi,name),x+w,y+44,20,QUIET,1.)
        label(im,("Flow is horizontal. Positive values favour forward motion." if d.ticket.pool else
                  "Drive scales three rear cat motors or the biped’s left leg. Friction scales sliding only."),
              59,976,23,COLD,face="Bold",width=1250)
        label(im,"Unseen physics can defeat even the best athlete.",59,1021,23,white)
        self.note(d)

    def sequence(self, d):
        im = self.panel(d,"CUE SHEET","Adjust one cue at a time. Each setting lasts until the next cue or a live override.",
                        "Use this schedule")
        n = len(d.cuesheet)
        k = d.mark
        t,p = d.cuesheet[k]
        for j,(start,q) in enumerate(d.cuesheet):
            end = d.cuesheet[j+1][0] if j+1<n else d.ticket.end
            x = 63+round(start/d.ticket.end*1790)
            w = round(end/d.ticket.end*1790) - x + 63
            c = (LIGHT, colors[1], LILAC, colors[0])[q.world]
            if d.ticket.pool and q != DEFAULT:
                c = MINT
            fill(im,x,354,max(1,w-2),63,c)
            if w > 150:
                label(im,describe(q,d.ticket.pool,True),x+w/2,384,25,
                      white if c==LIGHT else INK,.5,"Black",w-20)
            if j == k:
                border(im,x,348,max(1,w-1),75,gold,4)
                label(im,f"{t/1000:g} s",min(1785,x),313,27,gold)
            self.region((x,348,w,75),"pivot",j-k)
        label(im,"Gun",62,461,22,QUIET)
        label(im,f"{d.ticket.seconds} s finish",1856,461,22,QUIET,1.)
        self.button("‹",(64,523,89,90),"pivot",-1,disabled=k==0,size=42)
        self.button("›",(1762,523,89,90),"pivot",1,disabled=k==n-1,size=42)
        label(im,f"Cue {k+1} of {n}",205,567,29,QUIET)
        label(im,f"{t/1000:.1f} s",657,567,49,gold,.5,"BlackItalic")
        label(im,describe(p,d.ticket.pool),1252,567,39,white,.5,"BlackItalic",867)
        for j,dt in enumerate((-2000,-200,200,2000)):
            self.button(f"{dt/1000:+.1f} s",(61+j*196,674,177,77),"time",dt,disabled=k==0)
        self.button("Edit physics",(871,674,322,77),"power",c=MINT)
        self.button("Insert after",(1215,674,314,77),"insert")
        self.button("Remove",(1553,674,305,77),"cut",disabled=k==0,c=RED)
        label(im,"The gun stays at zero. Add a cue between the selection and the next change.",
              61,819,27,COLD,face="Bold")
        self.button("Restore event preset",(62,955,371,85),"stock",c=gold)
        label(im,"Every 0.2 s all controllers share a decision boundary.",473,998,23,COLD)
        self.note(d,872)

    def grid(self, d):
        im = self.panel(d,"HURDLE WORKSHOP",
                        "Mix real obstacles with any ground event. Only legal jumps count.",
                        "Set the track")
        self.button("Bars on" if d.barrier else "Bars off",(56,309,223,74),"toggle",on=d.barrier)
        for j,band in enumerate(HEIGHTS):
            self.button(band.title(),(309+252*j,309,235,74),"band",band,
                        on=not d.heights and d.band==band and d.barrier,accent=MINT)
        self.button("Seeded layout",(1573,309,284,74),"layout",c=COLD)
        if not d.barrier:
            label(im,"No obstacles. Select a height band or switch the bars on.",
                  960,611,38,white,.5,"BlackItalic")
            return
        bars = d.proposed().course()
        for j,(pos,h) in enumerate(bars[:7]):
            x = 57+260*j
            box = (x,414,242,330)
            fill(im,*box,CARD)
            label(im,f"Bar {j+1}   /   {pos:g} m",x+121,450,23,COLD,.5)
            height = round(h*222)
            fill(im,x+106,599-height,30,height,gold)
            fill(im,x+51,599,140,3,QUIET)
            label(im,f"{h*100:.0f} cm",x+121,646,31,white,.5,"BlackItalic")
            self.button("–",(x+11,684,103,52),"cm",j,-1)
            self.button("+",(x+126,684,103,52),"cm",j,1)
        for j,(key,title,n) in enumerate([("first","First bar",d.first),("gap","Spacing",d.gap)]):
            x = 57+921*j
            label(im,title,x,828,29,COLD)
            self.button("– 0.5 m",(x+230,790,166,76),key,-50)
            label(im,f"{n/100:g} m" if n else "Seeded",x+533,828,31,white,.5)
            self.button("+ 0.5 m",(x+668,790,166,76),key,50)
        label(im,f"{len(bars)} bars   /   Changes to a height repeat every seven bars on longer tracks.",
              58,978,24,MINT,width=1240)
        label(im,"Times, jumps and contacts are checked from the recorded substeps.",58,1021,23,COLD,face="Bold")

    def history(self, d):
        im = self.panel(d,"RACE HISTORY",
                        "Select a receipt to run the policies again and verify every command and state.",
                        None,"Back")
        if not d.files:
            label(im,"Your completed races will appear here.",960,601,40,COLD,.5,"BlackItalic")
        for j,file in enumerate(d.files[6*d.page:6*d.page+6]):
            y = 307+j*103
            box = 56,y,1806,90
            try:
                record = read_receipt(file)
                t = record["ticket"]
                name = LABELS[PRESETS.index(t["event"])]
                names = "   /   ".join(t["names"])
                key = f"{t['key']:08d}"
                seconds = f"{record['end']/1000:.2f} s"
            except (TypeError,KeyError,ValueError,OSError):
                label(im,"Cannot read "+file.name,69,y+45,25,RED)
                continue
            hot = self.region(box,"open",6*d.page+j)
            fill(im,*box, LIGHT if hot else CARD)
            label(im,file.name[:15]+" UTC",78,y+45,22,QUIET)
            label(im,name,381,y+45,27,white,face="BlackItalic",width=253)
            label(im,key,650,y+45,24,gold)
            label(im,names,855,y+45,25,COLD,width=778)
            label(im,seconds,1824,y+45,25,MINT,1.)
        self.pages(d,len(d.files),6,"receipts")
        self.note(d)

    def help(self, d):
        im = self.panel(d,"THE HOUSE RULES",
                        "Each policy controls its own MuJoCo body. The same audience changes reach every active lane.",
                        None,"Back")
        rows = (
            ("01","Make a field","Select any compatible checkpoint, including the same athlete twice.",
             "Q opens challenges. R randomizes the start. Keys 1–3 pick a favourite."),
            ("02","Start the race","Space starts or pauses. Use F11 for fullscreen. A lost window focus pauses play.",
             "Live changes wait for a common decision boundary, at most 0.20 s away."),
            ("03","Change physics","G moon • I ice • D weak leg • A/B push back or ahead • P opens custom settings.",
             "In water use G/I for thin or thick fluid and D/A for flow. Key 0 restores the schedule."),
            ("04","Judge the field","Furthest legal distance wins at the bell. A fall eliminates a biped.",
             "Hurdles require all bars, no contact, flight and a stable landing. Ties share first."),
            ("05","Look closer","S toggles quarter speed. Use 1–3 for the magnifier. Right arrow steps while paused.",
             "Review a receipt to repeat inference and physics. Exhibitions stay separate from research."),
        )
        for j,(n,title,a,b) in enumerate(rows):
            y = 300+j*145
            fill(im,58,y,1803,127,PANEL)
            label(im,n,89,y+62,45,colors[j%3],face="BlackItalic")
            label(im,title,208,y+62,31,white,face="BlackItalic",width=427)
            label(im,a,653,y+37,24,white,face="Bold",width=1172)
            label(im,b,653,y+88,24,COLD,face="Bold",width=1172)

    def results(self, d):
        rec = d.doc
        winners = rec["winners"]
        names = d.ticket.names
        lead = " + ".join(f"{i}  {names[i-1]}" for i in winners)
        line = (("Shared gold     " if len(winners)>1 else "Gold     ") + lead if winners
                else "No legal finisher")
        im = self.panel(d,d.ticket.title.upper(),line,None,"Set up race")
        detail = f"Start {d.ticket.key:08d}   /   {rec['end']/1000:g} s elapsed   /   {rec['applied']} manual cues"
        label(im,detail,56,314,26,COLD)
        if d.vote is not None:
            picked = d.vote+1 in winners
            label(im,f"Audience pick   /   Lane {d.vote+1}   {'wins' if picked else 'misses'}",
                  1863,314,27,MINT if picked else gold,1.)
        for j, (name, row) in enumerate(zip(names,rec["lanes"],strict=True)):
            x,y,c = 57,367+156*j,colors[j]
            bars = row["bars"]
            legal = sum(b["jump"] for b in bars)
            hits = sum(b["hit"]>=0 for b in bars)
            stamp = ("Fall" if row["fall"] else "Incomplete") if not row["legal"] else (
                "Gold" if j+1 in winners else "Legal")
            fill(im,x,y,1806,139,CARD)
            fill(im,x,y,9,139,c)
            self.icon(row["body"],133,y+68,49 if row["body"]=="walk" else 34,c)
            label(im,f"{j+1}    {name}",225,y+46,31,c,face="BlackItalic",width=485)
            label(im,f"{row['calls']:,} policy calls    /    {row['substeps']:,} steps",225,y+98,21,COLD)
            label(im,stamp,771,y+45,31,gold if j+1 in winners else MINT if row["legal"] else RED)
            sub = (f"{legal}/{len(bars)} jumps    •    {hits} hit" if bars else
                   f"{row['stop_ms']/1000:g} s on course")
            label(im,sub,771,y+96,23,white)
            label(im,f"{row['mm']/1000:.3f} m",1422,y+70,38,white,1.,"BlackItalic",345)
            self.button("Review lane",(1506,y+33,317,75),"inspect",j,c=c)
        close = close_call(rec)
        if close:
            i,j,margin = close
            rule = f"First two eligible lanes   /   {i+1} and {j+1}    •    {margin:.3f} m apart"
        elif d.ticket.hurdles:
            rule = "Only athletes finishing with every jump verified can win."
        else:
            rule = "Furthest legal displacement wins. Fallen athletes stop at their final pose."
        label(im,rule,59,865,27,white,width=1335)
        label(im,"Receipt saved" if d.saved else "No saved receipt",1859,865,25,
              MINT if d.saved else RED,1.)
        actions = [("Full replay","full"),("Finish   /   ¼ speed","finish"),
                   ("New start","random"),("Live rematch","again")]
        if rec["applied"]:
            actions.insert(2, ("Without crowd?","compare"))
        step = 1828//len(actions)
        for j,(title,act) in enumerate(actions):
            self.button(title,(56+step*j,949,step-22,87),act,on=act=="again",
                        c=MINT if act=="compare" else white,size=29,face="BlackItalic")
        self.note(d,880)
