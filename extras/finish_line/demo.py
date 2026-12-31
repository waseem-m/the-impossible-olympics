"""Fixed-camera, synchronized replay from certified substep poses on diagnostic courses."""
from pathlib import Path
import json
import time
import numpy as np
from academy.exam import centres
from fixed_race import sim
from tier1.common import save,read
from .data import rows,spacing


def record(p,r,sign,out,i):
    case=next(x for x in spacing(0,1,0) if x['offsets']==(sign,))
    reference=next(q for q in rows(out,'gap0-0',1,i) if q['variant']==case['variant'])
    row=sim.jump(r,sim.load(r),case['key'],case['layout'],12,True,line=24,native_sensors=True)
    for k in ('start','physics','finish','prefix','elapsed','time','failure','metres'):
        assert reference[k]==row[k]
    trace=np.array(row.pop('qpos'))
    row.pop('trajectory_x')
    # 50 fps. Preserve the exact last state, even on a partial final frame.
    indices=np.unique(np.r_[np.arange(0,len(trace),10),len(trace)-1])
    frames=centres(trace[indices])
    assert frames.shape==(len(indices),7,2,2)
    save(p,dict(row=row,frames=frames.round(5).tolist(),name=i,offset=sign,checksum=r['checksum']))


def produce(out,d,roster):
    jobs=[]
    for i in ('Living','Fast'):
        for shift in (0,-1.25,1.25):
            p=out/'demo'/f'{i}-{shift}.json'
            jobs.append((p,record,(p,roster[i],shift,out,i)))
    if d.batch('paired spacing demonstration',jobs):
        return True


def page(out):
    paths=list((out/'demo').glob('*.json'))
    if len(paths)!=6:
        return ''
    return HTML.replace('RACE_DATA',json.dumps([read(p) for p in sorted(paths)],separators=(',',':')))


HTML="""<!doctype html><meta charset=utf-8><title>The missing stride</title>
<style>body{background:#08152b;color:white;font:18px system-ui;margin:4vw}
h1{font:bold italic 3vw system-ui}button,select{font:inherit;border:0;border-radius:6px;padding:.5em;background:#ffe487}
canvas{width:100%;margin-top:2vw}input{width:100%}p{color:#c1d7ea}</style>
<h1>THE IMPOSSIBLE OLYMPICS &nbsp; / &nbsp; THE MISSING STRIDE</h1>
<p>Same start, same heights, frozen controllers. Only the middle hurdle moves.</p>
<select id=layout><option value=0>Even · 7 + 7 m</option><option value=-1.25>Short then long · 5.75 + 8.25 m</option>
<option value=1.25>Long then short · 8.25 + 5.75 m</option></select>
<button id=play>Play / pause</button> <button id=reset>Restart</button>
<select id=rate><option value=1>Real time</option><option value=.25>Quarter speed</option></select>
<canvas width=1680 height=640 id=track></canvas><input type=range id=bar min=0 max=12 step=.002 value=0>
<p>Development demonstration · 24 metres · actual MuJoCo geometry · 50 frames/s. Each lane stops at adjudication.</p>
<script>
const races=RACE_DATA,ctx=track.getContext('2d');let t=0,last=0,live=false;
function start(){t=0;live=true}layout.onchange=start;reset.onclick=start;play.onclick=()=>live=!live;
bar.oninput=()=>{live=false;t=+bar.value};
function scene(now){
 if(live)t+=(now-last)/1000*rate.value;last=now;
 const pair=races.filter(r=>r.offset==layout.value).sort((a,b)=>b.name.localeCompare(a.name));
 let end=Math.max(...pair.map(r=>r.row.elapsed));if(t>=end){t=end;live=false}bar.max=end;bar.value=t;
 ctx.fillStyle='#122846';ctx.fillRect(0,0,1680,640);
 for(let j=0;j<2;j++){
  const {frames,row,name}=pair[j],y=282+315*j,color=j?'#fba469':'#53e2ef',X=x=>85+x*62;
  ctx.fillStyle=color;ctx.font='bold italic 33px system-ui';ctx.fillText(j?'FAST LIVING':'ORIGINAL LIVING',48,y-217);
  ctx.fillStyle='white';ctx.font='26px system-ui';ctx.fillText(t>=row.elapsed?(row.finish?'FINISH':'OUT · '+row.failure):'',1050,y-217);
  ctx.fillText(Math.min(t,row.elapsed).toFixed(2)+' s',1480,y-217);
  ctx.fillStyle='#cb543e';ctx.fillRect(0,y,1680,28);ctx.fillStyle='#fff';ctx.fillRect(X(24),y-105,5,130);
  for(let [p,h] of row.layout){ctx.fillStyle='#ffd766';ctx.fillRect(X(p)-3,y-h*.62,6,h*.62);
   ctx.fillStyle='white';ctx.font='20px system-ui';ctx.fillText(p+' m',X(p)-26,y+22)}
  const f=frames[t>=row.elapsed?frames.length-1:Math.floor(t*50)];
  f.forEach(([[a,b],[c,d]],k)=>{ctx.lineCap='round';ctx.lineWidth=124*[.05,.05,.04,.06,.05,.04,.06][k];
  ctx.strokeStyle=k>3?'#aed1ea':color;ctx.beginPath();ctx.moveTo(X(a),y-62*b);ctx.lineTo(X(c),y-62*d);ctx.stroke()});
 }requestAnimationFrame(scene)
}requestAnimationFrame(scene)</script>"""
