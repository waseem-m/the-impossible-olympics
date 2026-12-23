"""Rebuild the two offline worked examples in the study guide from released starts."""
import argparse
import json
from pathlib import Path

from tier1.readout import HOME, unpack, motor, P, E

TEMPLATE = """<!-- LAB OPEN -->
<article class="experiment">
<h3 id="try-geometry">Which change costs more legal finishes?</h3>
<p>Start with Spring. Three bars stand at 6, 13 and 20 m. All six orders of 12, 22 and 32 cm appear equally often. Predict the outcome before changing one thing at a time. Then switch to Vault and try the seven-bar Cat race. Each course comparison uses the same 96 starts.</p>
<div class="controls">
<label>Hurdler <select id="whobars"></select></label>
<label><input type="checkbox" id="lift"> Change heights</label>
<label><input type="checkbox" id="gap"> Change spacing</label>
</div>
<p id="whichbars"></p><div class="tally" id="bartally" aria-hidden="true"></div>
<p class="answer" id="saybars" aria-live="polite"></p>
<details><summary>What should I notice?</summary>
<p>On its original course Spring qualified 92/96 times. Raising every bar by 2 cm gave 93/96. Shifting only the middle bar by half a metre gave 69/96. Doing both gave 65/96. The spacing change cost 23 finishes. One more finish with taller bars is weak evidence for a benefit.</p>
<p>Changing spacing can disturb the run-up to the next jump. We measured the loss, but this test cannot tell us which joint or phase caused it. The direction of the shift is tied to the order of heights. These results describe a particular runner and set of changes.</p>
<p>Vault scored 62, 62, 61 and 64 on its four layouts. Both scores and shifts depend on the athlete, the course and how much we move the obstacles. The Cat’s seven altered heights include increases and decreases. Its result cannot settle a species comparison.</p></details>
</article>
<!-- LAB CLOSE -->"""

RUN = """<!-- TRACK OPEN -->
<article class="experiment">
<h3 id="try-laws">Does the answer change with the score?</h3>
<p>Keep one body and all three training blocks together. Compare switching practice with static practice, then change which races count. The Earth-only school gives a reference.</p>
<div class="controls">
<label>Runner <select id="who"><option value="cat">Cat</option><option value="biped">Biped</option></select></label>
<label>Races <select id="laws"></select></label>
<label>Score <select id="metric"><option value="metres">Final distance</option><option value="survive">Survival</option><option value="credited">Upright credit</option><option value="inverted">Time inverted</option></select></label>
</div>
<div class="tally" id="runtally" aria-hidden="true"></div>
<p class="answer" id="saylaws" aria-live="polite"></p>
<details><summary>How should I read it?</summary>
<p>The primary comparison uses raw metres over five changing races. Each of three matched training blocks counts equally. Survival after a fall and distance can tell different stories. The Cat runs until the bell even upside down. Upright credit removes its positive progress during inversion and keeps backward slips. Raw distance still decides the race.</p>
<p>Compare the switching advantage on fixed courses with its advantage on changing courses. If a runner is faster on both, the gain can include a general locomotion benefit. The two sets also differ in time spent under each law.</p></details>
</article>
<!-- TRACK CLOSE -->"""

SCRIPT = """
<!-- INTERACTIVE OPEN -->
<style>
.experiment{background:#edf6f6;border-color:#14657b}
.controls{display:flex;gap:.5rem 1.15rem;align-items:center;flex-wrap:wrap}
.controls label{font-weight:650;display:flex;gap:.38em;align-items:center;flex-wrap:wrap}
.controls select{font:inherit;font-size:.93em;max-width:100%;padding:6px 8px;color:#12243a;border:1px solid #8bacb8;background:white;border-radius:5px}
.controls input{width:20px;height:20px;accent-color:#005d73}
.answer{font-weight:600}.tally{margin:18px 0}.tally div{display:grid;grid-template-columns:minmax(5rem,1.1fr) 4fr minmax(5.3rem,1fr);gap:10px;align-items:center;margin:9px 0}
.tally i{display:block;height:1em;background:#d7e5e7}
.tally b{display:block;height:100%;background:#17576f}.tally div+div b{background:#ba531f}.tally div+div+div b{background:#784ba3}
.tally em{font-style:normal;font-weight:700;text-align:right;font-variant-numeric:tabular-nums}
summary{font-weight:700;color:#005d73;cursor:pointer}
@media(max-width:560px){.tally div{font-size:.85em;gap:4px}table{font-size:.78em}th,td{padding:7px 3px;overflow-wrap:anywhere}td:first-child{min-width:3em}h1{overflow-wrap:anywhere}.tally{line-height:1.25}}
@media print{.controls{display:none}.tally i,.tally b{print-color-adjust:exact}}
</style>
<script>
(()=>{
const data=PAYLOAD;
const el=id=>document.getElementById(id);
const choices=(id,obj)=>{for(const [k,txt] of Object.entries(obj)) el(id).add(new Option(txt,k));};
const signed=(x,n=1)=>(x>0?'+':'')+x.toFixed(n).replace('-','−');
const row=(label,txt,val)=>'<div><span>'+label+'</span><i><b style="width:'+Math.min(100,Math.max(0,100*val))+'%"></b></i><em>'+txt+'</em></div>';
choices('whobars',Object.fromEntries(data.hurdles.map((v,i)=>[i,v.label])));
function obstacles(){
 const athlete=data.hurdles[Number(el('whobars').value)];
 const idx=Number(el('lift').checked)+2*Number(el('gap').checked);
 const n=athlete.count, a=athlete.scores[0], b=athlete.scores[idx];
 el('whichbars').textContent=(athlete.body==='cat'?'Seven bars in 80 m. The alternate set changes the seven heights by 1 to 3 cm. The five interior bars shift by 35 cm in alternating directions.':'Three bars in 24 m. The alternate set raises each by 2 cm. The middle bar shifts by 50 cm either way.')+' The comparison always keeps the starts paired.';
 const note=['Familiar','Heights','Spacing','Both'][idx];
 el('bartally').innerHTML=row('Original',a+'/'+n,a/n)+row(note,b+'/'+n,b/n);
 el('saybars').textContent=athlete.label+' finished '+b+' of '+n+'. Change from familiar conditions '+signed(100*(b-a)/n)+' percentage points. '+(n===96?'One frozen policy.':'Three continuations of one parent, 96 starts each.');
}
for(const id of ['whobars','lift','gap'])el(id).addEventListener('change',obstacles);
obstacles();
if(!data.running)return;
choices('laws',data.events);
function run(){
 const b=el('who').value, g=el('laws').value, v=el('metric').value;
 const y=data.running[b], k=v==='survive'?100:1;
 const unit=v==='survive'?'%':v==='inverted'?' s':' m';
 const raw=['T1','T5','T6'].map(a=>y[a][g][v]);
 const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
 const vals=raw.map(x=>k*mean(x)), limit=Math.max(1,...vals.map(Math.abs));
 const delta=raw[2].map((q,i)=>k*(q-raw[1][i]));
 el('runtally').innerHTML=vals.map((q,i)=>row(['Earth','Static','Switches'][i],q.toFixed(2)+unit,q/limit)).join('');
 el('saylaws').textContent='Switches minus static averaged '+signed(mean(delta),2)+(unit==='%'?' percentage points':unit)+'. The three paired gaps were '+delta.map(x=>signed(x,2)).join(', ')+'. '+(v==='inverted'?'Less time inverted is preferable.':'')+' Bars use this selection’s largest absolute value. Signed labels give the actual averages.';
}
for(const id of ['who','laws','metric'])el(id).addEventListener('change',run);
run();
})();
</script>
<!-- INTERACTIVE CLOSE -->"""


def payload(names):
    data = dict(hurdles=[], running={}, events=dict(dynamic="Five changing races", fixed="Four fixed laws",
                nine="All nine", **dict(zip(E, ("Earth", "Moon", "Ice", "Weak leg", "Moon surprise",
                "Ice surprise", "Motor surprise", "Moon then ice", "Ice then Moon")))))
    for name in names:
        z = unpack(HOME/"scores", name)
        groups = motor(z)["levels"]
        b = z["body"]
        if z["study"] == "living":
            labels = {"parent": "Spring" if b == "biped" else "Vault", "ordinary": "Ordinary",
                      "randomized": "Random order", "adversarial": "Rival order"}
            for arm, title in labels.items():
                cells = [groups[arm][key]["all"] for key in P]
                data["hurdles"].append(dict(body=b, label=b.title()+" / "+title, count=cells[0]["n"],
                                            scores=[x["finishes"] for x in cells]))
        elif z["study"] == "running":
            data["running"][b] = {m: {g: {v: [groups[m][g][str(s)][v] for s in z["blocks"]]
                for v in ("metres", "survive", "inverted", "credited")} for g in data["events"]}
                for m in ("T1", "T5", "T6")}
    if len(data["running"]) != 2:
        data["running"] = None
    return data


def embed(f):
    text = f.read_text()
    names = [name for name in ("biped-living", "cat-living", "cat-running", "biped-running")
             if (HOME/"scores"/(name+".json.gz")).exists()]
    assert names[0] == "biped-living"
    obj = payload(names)
    scripts = SCRIPT.replace("PAYLOAD", json.dumps(obj, separators=(",", ":"), allow_nan=False))
    for kind, data, before in (("LAB", TEMPLATE, '<h2 id="rivals">'), ("TRACK", RUN if obj["running"] else "",
                                '<h2 id="hurdles">'), ("INTERACTIVE", scripts, "</main>")):
        opening = "<!-- "+kind+" OPEN -->"
        closing = "<!-- "+kind+" CLOSE -->"
        if opening in text:
            a = text.index(opening)
            b = text.index(closing)+len(closing)
            text = text[:a]+data.strip()+text[b:]
        elif data:
            assert text.count(before) == 1
            text = text.replace(before, data.strip()+"\n"+before)
    if text != f.read_text():
        f.write_text(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", nargs="?", type=Path, default=HOME.parents[2]/"docs/tier1/STUDY.html")
    embed(p.parse_args().file)
