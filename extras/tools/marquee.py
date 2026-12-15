"""Create the local film index with answer cards from trajectory and score records."""
from pathlib import Path
import argparse
import csv
import json
import hashlib
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
FILMS=ROOT/"films"
PLAYER=ROOT/"player"
GAMES={
    "cat":("Cat hurdles","Seven real obstacles","The cats face 30 to 42 cm hurdles over a 20-second sprint.",
           "Would you pick the fastest flat sprinter or the runner that avoids the most collisions?"),
    "walk":("Biped hurdles","Mind the second foot","A clean crossing requires the entire articulated body to pass the far edge.",
            "Watch the first landing. Does a successful jump guarantee another stride?"),
    "pool":("Freestyle","How far did it really swim?","The white ring follows the origin of Point’s torso frame. Gold marks each swimmer’s centre of mass.",
            "Which marker should decide the winner? Can a swimmer collect distance just by turning around?"),
    "earth":("Biped on Earth","The home stretch","Three bipeds start on level ground. Everything stays at Earth settings.",
             "Does a changing-world specialist need to give up speed on Earth?"),
    "moon":("Moon Bounce","One small step","At 5 s gravity drops to one quarter. Earth returns at 12 s.",
             "Look at the first steps back on Earth. Which athlete can still alternate its feet?"),
    "ice":("Butter Track","Five percent grip","At 5 s both contact surfaces lose 95% of their sliding friction. The effect lasts seven seconds.",
            "A sliding torso still moves forward. Does the athlete stay balanced?"),
    "leg":("Sleepy Leg","The left leg goes on strike","All three motors on the left deliver 35% of their commanded drive for seven seconds.",
            "When the motors recover at 12 s, how far does each runner go in the next two seconds?"),
    "mix":("The Medley","The Moon meets the rink","Earth, then low gravity, then ice, then Earth. Each world lasts five seconds.",
            "Will a specialist handle the direct change from low gravity to ice?")
}


def results(data):
    table=data["results"]
    task=data["ticket"]["event"]
    if task=="pool":
        p=table[0]
        return (f"Point’s root moved {p['root']:.2f} m. Its centre of mass moved {p['metres']:.2f} m. "
                f"Centre travelled {table[1]['metres']:.2f} m and Surge {table[2]['metres']:.2f} m on the same start.")
    def entry(r):
        n=r.get("jumps")
        if n is not None:
            return f"{r['athlete']} made {n} verified jump"+("" if n==1 else "s")+f" and travelled {r['metres']:.1f} m."
        return (r["athlete"]+" "+("finished" if r["finish"] else f"fell at {r['seconds']:.2f} s")+
                f" with {r['metres']:.1f} m.")
    if task=="leg":
        return " ".join(f"{r['athlete']} travelled {r['post2']:.2f} m." for r in table)+" These are 12 to 14 s distances, with no progress credited after a fall."
    return " ".join(map(entry,table))


def build(preview):
    clips=[]
    def put(name,group,short,title,question,prompt,evidence,poster=None,kind="Filmed start"):
        path=FILMS/(name+".json")
        if not path.exists() and preview:
            return
        desc=json.loads(path.read_text())
        mp4=path.with_suffix(".mp4")
        assert hashlib.sha256(mp4.read_bytes()).hexdigest()==desc["sha256"]
        frame=(FILMS/"stills"/(name+f"-{poster:04}.jpg")) if poster is not None else sorted((FILMS/"stills").glob(name+"-*.jpg"))[1]
        assert frame.is_file(),frame
        small=PLAYER/"posters"/(name+".jpg")
        small.parent.mkdir(exist_ok=True)
        with Image.open(frame) as im:
            im.thumbnail((320,180),Image.Resampling.LANCZOS)
            im.save(small,quality=91,optimize=True)
        def loc(p):
            return p.relative_to(ROOT).as_posix()
        clips.append(dict(name=name,kind=kind,group=group,short=short,title=title,question=question,
            prompt=prompt,evidence=evidence or results(desc["data"]),mp4=loc(mp4),art=loc(frame),
            thumb=loc(small),seconds=round(desc["frames"]/desc["fps"],1),details=loc(path)))

    if not preview:
        from tools.assemble import SEQUENCES,chapters
        key="Classroom_90"
        record=FILMS/(key+".json")
        main=json.loads(record.read_text())
        video=record.with_suffix(".mp4")
        assert main["chapters"]==chapters(SEQUENCES[key]) and main["frames"]==4500
        assert main["seconds"]==90 and main["sha256"]==hashlib.sha256(video.read_bytes()).hexdigest()
        frame=FILMS/"stills"/"overture-0152.jpg"
        small=PLAYER/"posters"/"overture.jpg"
        small.parent.mkdir(exist_ok=True)
        with Image.open(frame) as im:
            im.thumbnail((320,180),Image.Resampling.LANCZOS)
            im.save(small,quality=91,optimize=True)
        cat,walk=(json.loads((FILMS/("verdict-"+q+".json")).read_text())["data"] for q in ("cat","walk"))
        clips.append(dict(name=key,kind="Classroom cut",group="Start here",short="The 90-second test",
            title="How high is high enough?",
            question="One policy for each body, three heights and a deliberately wrong reading. Watch for a change before contact.",
            prompt="If a robot jumps higher, was it reacting to the height reading or did the bar push it up?",
            evidence=f"On 100 starts each, the cat made {cat['correct']} verified jumps with a true reading and {cat['low']} with a false one. The biped made {walk['correct']} and {walk['low']}. All four counts are for a solid 40 cm first bar.",
            mp4=video.relative_to(ROOT).as_posix(),art=frame.relative_to(ROOT).as_posix(),
            thumb=small.relative_to(ROOT).as_posix(),seconds=90,details=record.relative_to(ROOT).as_posix()))

    for task,clip,title,question,before in (
            ("cat","gauge-jumps","Gauge · Cat","How much higher is the second jump?",
             "With accurate readings Gauge clears all three. At the solid 40 cm hurdle, both lower readings cause contact."),
            ("walk","leap-jumps","Leap · Biped","Does reading a hurdle correctly always change the score?",
             "Leap jumps higher with each reading, but clears the 40 cm hurdle even when told 12 cm on this start.")):
        record=FILMS/(clip+".json")
        if preview and not record.exists():
            continue
        description=json.loads(record.read_text())
        data=description["data"]
        with (ROOT/"results/analysis/response_summary.csv").open(newline="") as f:
            trial,=[r for r in csv.DictReader(f) if r["task"]==task and r["label"]=="teach"]
        assert data["athlete"]==title.split()[0] and trial["source"]==data["source"]
        assert data["key"]==81001 and trial["n"]=="100"
        b={r["branch"]:r for r in data["branches"]}
        across=[int(b[k]["jump"]) for k in ("low","mid","high","under","fixedHigh")]
        assert across==([1,1,1,0,0] if task=="cat" else [1,1,1,1,1])
        gaps=", ".join(f'{100*float(b[k]["peak_gap"]):.1f}' for k in ("low","mid","high"))
        put(clip,"The height test",title,question,
            "One height specialist at 12, 26 and 40 cm. Then keep the obstacle at 40 cm and change only the reading.",
            "Watch for a bigger gap under the feet. Does either lower reading lead to a hit?",
            f"{before} Peak floor gaps were {gaps} cm. Over 100 other starts, the true 40 cm reading yielded "
            f'{trial["actual40"]} jumps and the 12 cm reading yielded {trial["under40"]}.',
            description["frames"]//2-3)
    put("height-gauge-81001","The height test","Can it read the bar?","How high is high enough?",
        "One cat clears three heights. Now raise every obstacle to 40 cm and keep its three readings.",
        "The two lower jumps both peak above their own bars. Will either one still work when the obstacle is taller?",
        "The same controller reached peak gaps of 30, 48 and 55 cm. Only the correct 40 cm reading produced a verified jump in the second race. The timing of the feet mattered too.",596)
    put("training-room","The height test","During training","When did the two jumps split?",
        "Watch the same instant after every round of practice. The controller starts with one response for every bar.",
        "The 40 cm jump stays the same. Which parts of the 12 cm jump are changing?",
        "The existing high response was deliberately protected. PPO could learn different commands at other readings. The lines at the bottom show the average marker gap on 24 other starts.")
    def sensor_replay(task):
        name="marker-"+task
        rec=FILMS/(name+".json")
        if preview and not rec.exists():
            return
        data=json.loads(rec.read_text())["data"]
        low,high=data["branches"]
        delta=100*(float(high["peak_gap"])-float(low["peak_gap"]))
        label="cat" if task=="cat" else "biped"
        put(name,"The height test","No bar · "+label,"Take the bar away",
            "On flat ground the "+label+" still receives a height. Two copies see different readings on one clock.",
            "Can a contact force explain what happens if there is no obstacle?",
            f"Reading 40 instead of 12 cm changed the peak floor gap by {delta:+.1f} cm within a metre of the mark. The clock first freezes as the blue copy crosses. Each peak is measured on its own timeline. These runs have no jump verdict.",data["bounds"][1],"Sensor check")
    def verdict(task):
        name="verdict-"+task
        path=FILMS/(name+".json")
        if preview and not path.exists():
            return
        v=json.loads(path.read_text())["data"]
        assert v["total"]==100 and not v["preview"]
        label="cat" if task=="cat" else "biped"
        put(name,"The height test","100 starts · "+label,"Did the height reading help?",
            "The same "+label+" as in the film faces one solid 40 cm bar on each of 100 new starts.",
            "How often would a wrong height reading turn a good jump into a miss?",
            f"The accurate reading helped on {v['plus']} starts and hurt on {v['minus']}. On a flat track it changed the mean peak floor gap by {v['delta']:+.1f} cm. Each comparison keeps the weights and approach fixed.",284,"100 paired starts")
    sensor_replay("cat")
    verdict("cat")
    put("height-first-81001","The height test","An earlier checkpoint","What if an earlier policy sees the same bar?",
        "One cat sees 12, 26 and 40 cm hurdles. In the second replay every hurdle is 40 cm tall.",
        "The top copy still sees 12 cm. Will it take off differently if all three tracks are identical?",
        "On start 81001 the cat jumped all three actual heights. At 40 cm it hit the obstacle when told 12 cm. The other two readings produced clean jumps.",342)
    put("height-first-91010","The height test","Three different leaps","One runner, three different leaps",
        "Three copies of one policy approach the same part of the track. Only the obstacle and reading change.",
        "Predict the order of the three peak gaps. Do all three copies leave the ground at the same point?",
        "At 12, 26 and 40 cm, peak floor gaps were about 33, 46 and 55 cm. Only the accurate 40 cm reading produced a verified jump over the 40 cm bar here.",314,"Selected example")
    put("height-biped-90102","The height test","One leap fits all?","A good jump can hide a poor reading",
        "An early biped clears three real heights on the same approach.",
        "Does clearing all three obstacles mean the runner adjusted its jump to match?",
        "The three peak gaps are all close to 41 cm. It also jumped the 40 cm bar when told 12 cm. This example alone gives little evidence of height control.",437,"Selected example")
    put("height-learning-81001","The height test","The biped reads the bar","A taller jump for a taller bar",
        "The same biped first sees three different heights. Then every bar is 40 cm high.",
        "The first three jumps look similar. Does a few centimetres of extra height make a difference?",
        "The gaps were 41.0, 44.2 and 46.0 cm. On the same 40 cm hurdle the copies told 12 and 26 cm both made contact. The correct reading led to a verified jump.",489)
    sensor_replay("walk")
    verdict("walk")
    if not preview or (FILMS/"height-shuffled-81001.json").is_file():
        put("height-shuffled-81001","The height test","Twice the lift","Would a bigger response help more?",
            "A biped practised on seven height bands in shuffled order. The lowest jump is half as high as the tallest.",
            "All three copies cleared their own obstacles. Will the smallest jump work on the very same approach to a 40 cm bar?",
            "Peak floor gaps were 42.9, 64.0 and 86.1 cm. Here even the shortest jump cleared the 40 cm obstacle. Clear evidence that the heights affect motion can coexist with an identical score.",636)
    if not preview or (FILMS/"photo-review.json").is_file():
        put("photo-review","The height test","You be the judge","Who clips the hurdle?",
            "Two different biped policies read 12 cm on a 40 cm box. Their replays line up at torso crossing.",
            "Pause when the timer reaches zero. Orange has a 40.9 cm floor gap and blue has just 28.2 cm. Who will touch the obstacle?",
            "Orange makes contact 86 ms after the torso crosses. Blue brings its trailing foot up in time and clears the box by 16.2 mm. With the true reading both clear it. These are separate runs from start 81001.",323,"Foot camera")
    put("one-centimetre","The height test","One centimetre","Can one centimetre change a jump?",
        "One frozen biped reads 12 cm. The physical bars are 41 and 42 cm. Its approach is identical in both lanes.",
        "Pause at 4.688 s on the stadium clock. Will the trailing foot touch the taller hurdle?",
        "The robot clears 41 cm by 6.7 mm at its nearest sampled pose. On 42 cm the solver records a hit in the next 2 ms. The correct reading restores the jump. All three runs end in falls later on this course.",396,"Selected height comparison")
    if not preview or (FILMS/"half-metre.json").exists():
        study=json.loads((FILMS/"half-metre.json").read_text())["data"]
        close,far=study["heats"]
        other={r["x"]:r["made"] for r in study["comparison"]}
        put("half-metre","The height test","Move the bar","Half a metre can change the result",
            "Both runners see a 40 cm hurdle. Move just one of the obstacles 50 cm down the track.",
            "Would the lower lane do better with a shorter hurdle? Try all 33 settings in the height slider.",
            f"The height cue arrived {study['lag']} ms later. At 10 m the biped jumped {sum(close['outcomes'])} of 33 heights on this start, and at 10.5 m it jumped {sum(far['outcomes'])}. On 24 other starts at 40 cm the two scores were {other[10]} and {other[10.5]}.",
            kind="Placement test")
    for task,body in (("cat","cat"),("walk","biped")):
        name="steps-"+task
        file=FILMS/(name+".json")
        if preview and not file.is_file():
            continue
        track=json.loads(file.read_text())["data"]
        result=track["result"]
        bars=track["bars"]
        assert [round(100*b["height"]) for b in bars]==[12,26,40,12,40,26,40]
        assert sum(b["jump"] for b in bars)==result["jumps"]
        jumps=[str(b["bar"]) for b in bars if b["jump"]]
        what=("Verified at bar"+("s" if len(jumps)>1 else "")+" "+", ".join(jumps)+". "
              if jumps else "No verified jumps. ")
        what+=f"The {body} "+("finished" if result["finish"] else f"fell at {result['seconds']:.2f} s")
        what+=f" after {result['metres']:.1f} m. Each approach starts in a new pose. Use the height slider for a matched comparison."
        put(name,"The height test","The staircase · "+body,"Seven bars, one "+body,
            "12, 26, 40, 12, 40, 26, 40 cm. One continuous run with slower playback near each bar.",
            "Will it still be in position to jump when a low hurdle follows a high one?",what)
    put("timing","The height test","Is higher always better?","A tall jump can be too late",
        "One biped sees two heights. First run it on a flat track. Then add a real 40 cm hurdle.",
        "The orange copy reaches a slightly higher peak on flat ground. Which copy actually gets past the bar?",
        "On flat ground orange still touches the floor when its torso crosses. Blue has a 17.9 cm floor gap and both feet are still behind the line. Only blue clears the real 40 cm hurdle. This selected example shows why position and timing matter.",kind="Selected example")
    put("shorter-bar","The height test","The shorter bar","Which hurdle catches the biped?",
        "Watch all four attempts on one high course. Each freeze shows the closest approach or the first impact.",
        "Two 40 cm bars. Then 38 cm. Then 34 cm. Does the last one look easier?",
        "The fourth catches the biped. It had already passed three higher barriers. This training checkpoint finished only 1 of 24 validation races.",114,"Selected example")
    reverse=FILMS/"reversal.json"
    if reverse.exists():
        proof=json.loads(reverse.read_text())["data"]
        sample=proof["benchmark"]
        a,b=sample["scores"]["actual"],sample["scores"]["low"]
        assert sample["n"]==len(a)==len(b)
        put("reversal","The height test","Truth or twelve?","Could a false reading win?",
            "One biped runs twice on each of two high courses. Orange always sees 12 cm. Blue receives the true height.",
            "Does the winner repeat on the second course?",
            f"Across {sample['n']} practice starts, the true reading yielded more verified jumps on {sample['up']}, fewer on {sample['down']} and a tie on {sample['same']}. "
            f"It averaged {sum(a)/len(a):.2f} of seven versus {sum(b)/len(b):.2f}. The two films were selected for contrast.",
            167+672,"Selected races")
    elif not preview:
        raise FileNotFoundError(reverse)
    put("seven","The height test","Seven in a row","Can you trust one perfect race?",
        "One biped, seven 32–42 cm hurdles. Watch all 20 seconds on selected practice start 90102.",
        "Vote before the results card. How many of 48 other races did this controller finish?",
        "It cleared seven in the highlight. The same checkpoint then finished zero of 48 other high courses and averaged 1.25 jumps. Choosing one spectacular race can completely change the story.",307,"Selected example")
    put("four-landings","The height test","Four landings","Four jumps and no taps",
        "The biped runs for 20 seconds. Watch four hurdles in one selected heat, with the closest approach marked.",
        "The bars get taller. Is the biped lifting more, or just running out of room?",
        "The first four bars are 32, 34, 39 and 38 cm. Peak gaps all stay between 43 and 45 cm. On the last two jumps the nearest body parts come within 5 mm of contact. It has no time left to reach the fifth.",114,"Selected example")
    put("collision-test","The height test","Collision test","Does the hurdle push back?",
        "Repeat identical commands with a solid 38 cm hurdle and with that hurdle disabled.",
        "Will both bodies lose horizontal distance directly after contact?",
        "After 100 ms, the cat was 24.5 cm behind the no-box replay. The biped’s torso tipped 11.1 cm farther forward. The first velocity difference was at impact for both.",167,"Physics check")
    if not preview or (FILMS/"pool-lens.json").is_file():
        water=json.loads((FILMS/"pool-lens.json").read_text())["data"]
        one=water["first_s"]
        margin=100*(one[1][1]-one[0][1])
        put("pool-lens","The pool","Which point wins?","The moving target",
            "Two swimmers start with identical weights and learn to advance different points. Watch the one-second split.",
            "Can the leader change without either swimmer moving?",
            f"The white ring puts Orange ahead. Re-score exactly the same frame by centre of mass and Blue leads by {margin:.1f} cm. "
            f"After 20 s Blue travelled {water['history'][1][-1]['body']:.2f} m and Orange {water['history'][0][-1]['body']:.2f} m. This is one matched pair, separate from the three-lane race.",403,"Matched training pair")
    for event,(short,title,question,prompt) in GAMES.items():
        put("race-"+event,"Full events",short,title,question,prompt,None,579 if event in ("moon","ice","leg") else 907)
    put("pilot-jump","Earlier checkpoints","A first clean jump","A cat finds its feet","An early checkpoint over a solid barrier.",
        "Watch the feet as the body passes. Is any part still supported by the floor?",
        "This selected jump passed the flight, contact and landing checks. It only establishes that one successful jump occurred.",77,"Selected example")
    put("first-walk","Earlier checkpoints","The first biped jump","The biped takes off","An early successful jump over a 32 cm hurdle.",
        "Can the runner finish the full race after landing?",
        "The jump lasts just over half a second and the athlete lands upright, then falls later in the race.",178,"Selected example")
    assert clips and len(set(c["name"] for c in clips))==len(clips)
    (PLAYER/"programme.js").write_text("window.PROGRAMME="+json.dumps(clips,ensure_ascii=False,indent=2)+";\n")
    print(len(clips),"verified films indexed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    build(p.parse_args().preview)
