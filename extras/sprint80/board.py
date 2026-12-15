"""Build an offline race explorer from the published time matrix using Python alone."""
import csv
import json
from pathlib import Path
import sys


def build(source, dest):
    with source.open() as f:
        r = csv.reader(f)
        names = next(r)[2:]
        rows = [[family,*[int(t) if t else None for t in ts]] for key,family,*ts in r]
    assert len(rows)==700 and len(names)==56
    data = json.dumps([names,rows],separators=(",",":"))
    dest.write_text(PAGE.replace("DATASET",data))


PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>80 m • The Impossible Olympics</title>
<style>
body{margin:5% auto;padding:0 4%;max-width:950px;background:#071832;color:#eef6ff;font:17px system-ui}
h1{font:italic 900 clamp(30px,6vw,64px) system-ui;letter-spacing:-2px;margin:8px 0}
b{color:#ffcd55}select,input{accent-color:#4deaff;font:inherit;padding:7px;border-radius:6px;max-width:100%}
label{display:inline-block;margin:12px 16px 12px 0}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #284164;padding:12px 4px}
td:first-child,th:first-child{text-align:left}p{color:#adc3de;line-height:1.5}
span{display:block;height:6px;border-radius:4px;margin-top:4px}
@media(max-width:600px){table{font-size:12px}}
</style><b>THE IMPOSSIBLE OLYMPICS &nbsp; / &nbsp; DEVELOPMENT</b>
<h1>WHO WINS THE 80 M?</h1>
<p>Seven clean jumps. A single touch ends the race. Change the rival or move the deadline to see which strategy pays.</p>
<label>Course <select id=course><option value=all>All seven families</option></select></label>
<label>Opponent <select id=rival><option value=panel>Training pool</option><option value=fresh>Transfer pool</option>
<option value=field>All four at once</option></select></label>
<label>Deadline <input type=range id=clock min=1800 max=2300 step=5 value=2000> <b id=time></b></label>
<table><thead><tr><th>Controller</th><th>Legal</th><th>Mean*</th><th>By deadline</th><th>Wins</th></tr></thead><tbody id=body></tbody></table>
<p>* Seconds among legal finishes, averaged equally across seeds with finishes. Deadline counts every start and leaves race rules unchanged. Tied leaders win. Two disqualifications yield no winner. Pool scores average one-on-one outcomes. Field requires beating or tying every legal rival.</p>
<p>Eight training seeds per reward and sensor condition. Vault is the single parent. Range always reads 40 cm. Each family uses the same 100 starts. Flat means constant height, n and b span ±3 and ±6 cm. Wide spans 10–42 cm. Percentages are descriptive.</p>
<script>
const [names,rows]=DATASET;
const field=['seven','varied','pace','gauge'], fresh=['usual','repeat','vault40'];
const el=id=>document.getElementById(id);
for(const f of new Set(rows.map(r=>r[0]))) el('course').add(new Option(f,f));
for(const n of [...field,...fresh]) el('rival').add(new Option(n,n));
const groups=['safe-true','fast-true','win-true','safe-range','fast-range','win-range','vault','vault40'];
function compute(g,c,v,t){
 const ids=names.map((n,i)=>n===g||n.startsWith(g+'-')?i+1:0).filter(Boolean);
 const rivals=(v==='panel'||v==='field'?field:v==='fresh'?fresh:[v]).map(n=>names.indexOf(n)+1);
 let count=0,legal=0,early=0,wins=0;
 const times=ids.map(()=>[]);
 for(const row of rows)if(c==='all'||row[0]===c)for(const i of ids){
   count++;const x=row[i];if(x===null)continue;
   legal++;times[ids.indexOf(i)].push(x);early+=x<=t;
   const k=rivals.filter(j=>row[j]===null||x<=row[j]).length;
   wins+=v==='field'?Number(k===4):k/rivals.length;
 }
 const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
 return [legal/count,legal?mean(times.filter(a=>a.length).map(mean))/100:null,early/count,wins/count];
}
function update(){
 const t=Number(el('clock').value);el('time').textContent=(t/100).toFixed(2)+' s';
 el('body').innerHTML=groups.map((g,i)=>{
 const color=['#ff9050','#47ddff','#cf93ff','#ff9050','#47ddff','#cf93ff','#fff','#fff'][i];
 const [q,s,e,w]=compute(g,el('course').value,el('rival').value,t);
 const pct=x=>(100*x).toFixed(1)+'%';
 return '<tr><td style="color:'+color+'">'+g+'</td><td>'+pct(q)+'</td><td>'+(s?s.toFixed(2):'—')+'</td><td>'+pct(e)+'</td><td>'+pct(w)+'<span style="background:'+color+';width:'+pct(w)+'"></span></td></tr>';
 }).join('');
}
document.oninput=update;update();
</script></html>"""


if __name__=="__main__":
    folder = Path(sys.argv[1])
    build(folder/"times.csv",folder/"scoreboard.html")
