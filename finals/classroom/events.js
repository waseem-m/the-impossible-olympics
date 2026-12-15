"use strict";
(() => {
const D=window.OLYMPICS
const roster=["Blitz","Atlas","Jolt"]
const accents=["orange","blue","purple"]
const names={MC:"REINFORCE",Baseline:"With baseline",TD:"One-step actor–critic",PPO:"PPO with GAE"}
const choices={champion:0,vote:0,method:0}
const events={
  start:{title:"Opening"},
  growth:{title:"From the first stumble to a sprint",movie:"growth"},
  camps:{title:"Pick a champion",pick:"champion",choices:roster},
  earth:{title:"01  The Qualifier",movie:"qualifier"},
  body:{title:"States, actions and rewards"},
  loophole:{title:"Bonus   /   Does this count?",movie:"loophole"},
  practice:{title:"Match the training exposure"},
  ppo:{title:"Why PPO? One real update"},
  choice:{title:"Which algorithm will win?",pick:"method",choices:Object.values(names)},
  methods:{title:"The algorithm race",movie:"methods"},
  learn:{title:"What repeated across five seeds?"},
  spread:{title:"How much exploration helps?"},
  moon:{title:"02  Moon Bounce",movie:"moon"},
  butter:{title:"03  Butter Track",movie:"butter"},
  sleepy:{title:"04  Sleepy Leg",movie:"sleepy"},
  vote:{title:"Choose the Medley order",pick:"vote",choices:["Moon first","Ice first"]},
  finale:{title:"05  The Medley",movie:"branch"},
  pairs:{title:"What repeated across eight trios?"},
  mirror:{title:"Reverse the surprise"},
  swap:{title:"Change the controller at the bell",movie:"swap"},
  swaplab:{title:"What did the handoffs reveal?"},
  repeat:{title:"Does temporary power loss tell the whole story?"},
  stride:{title:"Can the walker keep taking turns?",movie:"stride"},
  finish:{title:"What did the athletes learn?"},
  ghost:{title:"Atlas races its unchanged twin",movie:"ghost"},
  physics:{title:"Compare the physics side by side",movie:"physics"},
  medley:{title:"Moon first, then ice",movie:"medley"},
  reverse:{title:"Ice first, then Moon",movie:"reverse"},
  walker:{title:"Walking and hopping"},
  timing:{title:"The first two seconds back"},
  gradient:{title:"A steadier gradient"},
  settings:{title:"Which PPO settings mattered?"},
  gauges:{title:"What if the gauges go dark?"},
  transfer:{title:"Transfer to a standard track"},
  clipping:{title:"Try the PPO clipping rule"},
  retry:{title:"Atlas races three rewards",movie:"rewards"},
  reward:{title:"A different reward for posture"},
  tuning:{title:"Two searches for a step size"},
  rates:{title:"What if the learning rate was too low?"},
  friction:{title:"What if the feet have equal grip?"},
  reliable:{title:"How long must one foot carry the load?"},
  trainagain:{title:"Can we train another good walker?"},
  banks:{title:"Were the new starts harder?"},
  longer:{title:"Runners trained for 20 seconds"},
  lengths:{title:"Will the walker last 100 seconds?"},
  evidence:{title:"Evidence and credits"}
}
const order=Object.keys(events).slice(1,Object.keys(events).indexOf("ghost"))
const cup=["camps","earth","moon","butter","sleepy","vote","finale"]
const branch=id=>id==="branch"?(choices.vote===2?"reverse":"medley"):id
const pages={}
const $=s=>document.getElementById(s)
const num=(v,d=2)=>Number(v).toFixed(d).replace(/^-0\.00$/,"0.00")
const sign=(v,d=2)=>(v>0?'+':'')+num(v,d).replace(/^-/, "−")
const pct=(n,d=0)=>num(100*n,d)+"%"
const button=(text,action,style='')=>'<button class="'+style+'" data-action="'+action+'">'+text+'</button>'
const push=(label='Continue')=>button(label,'next','launch')
const action=(label,note)=>'<div class="actions"><div id="answer" class="answer">'+note+'</div>'+push(label)+'</div>'
const shell=(title,lead,body,kicker='')=>'<section class="stage">'+
  (kicker?'<div class="kicker">'+kicker+'</div>':'')+'<h2>'+title+'</h2>'+
  (lead?'<p class="intro">'+lead+'</p>':'')+body+'</section>'
const split=(left,right,large=false)=>'<div class="two'+(large?' big':'')+'"><div class="col">'+left+'</div><div class="col">'+right+'</div></div>'
const table=(cols,values,style='num')=>'<table class="'+style+'"><thead><tr>'+cols.map(k=>'<th>'+k+'</th>').join('')+
  '</tr></thead><tbody>'+values.map(row=>'<tr>'+row.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
const deck=(body,bg)=>'<section class="stage hero" style="background-image:url(artwork/'+bg+'.jpg)"><div class="homecopy">'+body+'</div></section>'
const datum=(name,bucket=D.contrasts,condition=()=>true)=>bucket.find(r=>r.metric===name&&condition(r))
const result=(metric,time='finish',group='All')=>datum(metric,D.contrasts,r=>r.event===group&&r.cut===time)
const compass='A positive gap favors <span class="purple">Jolt</span>. A negative gap favors <span class="blue">Atlas</span>.'
const badge=(n,txt)=>'<span class="'+accents[n]+'">'+(txt||roster[n])+'</span>'
const fallback=()=>shell('This chapter needs the study results','Use the finished presentation folder.',action('Next',''))
const option=(i,body)=>'<button data-option="'+i+'" aria-pressed="false">'+body+'</button>'

pages.start=()=>deck(
  '<div class="kicker">University of Haifa &nbsp; / &nbsp; Reinforcement learning</div>'+
  '<h1>The impossible<br><em>Olympics</em></h1>'+
  '<p>Can a runner learn to handle a surprise by practising when the physics changes?</p>'+
  '<nav>'+button('Start the show','show','launch')+button('Race only','cup')+button('Chapters','menu')+'</nav>'+
  '<small>'+button('H for controls','help')+' &emsp; '+button('F for fullscreen','full')+'</small>','start')

pages.camps=()=>shell('Who gets your vote?',
  'Three copies of the same body. Only their practice schedules differ.',
  '<div class="pick">'+roster.map((r,i)=>option(i+1,
    '<img alt="" src="artwork/'+r.toLowerCase()+'.png"><b class="'+accents[i]+'">'+(i+1)+' &nbsp; '+r+'</b><span>'+
    ['Blitz trains only on Earth.','Atlas practises one world per race.','Jolt can change worlds mid-race.'][i]+'</span>')).join('')+'</div>'+
    action('Run the Qualifier','The farthest runner earns 3 points, the next 2 and the last 1.'))

pages.body=()=>{
  const z=Array.from({length:6},(_,i)=>D.controls['z'+i])
  const motors=['Rear thigh','Rear shin','Rear foot','Front thigh','Front shin','Front foot']
  const left='<h3>Six Gaussian motor commands</h3>'+
    '<div class="ctrl fine"><span class="motor">Motor</span><span style="width:17cqw">Bounded range</span><span class="v">Draw</span><span class="v">Sent</span></div>'+
    z.map((u,i)=>{
      const v=Math.max(-1,Math.min(1,u))
      return '<div class="ctrl"><span class="motor">'+motors[i]+'</span><span class="shaft"><i style="background:'+
        (v===u?'var(--blue)':'var(--gold)')+';left:'+(v<0?(1+v)*50:50)+'%;width:'+Math.abs(v)*50+
        '%"></i></span><span class="v">'+num(u)+'</span><span class="v">'+num(v)+'</span></div>'
    }).join('')
  return shell('How a stride earns its reward','A real decision at 1.10 s in Jolt’s first pilot rollout.',
    split(left,'<h3>21 inputs every 0.05 seconds</h3><p>Eight pose values and nine velocities describe the body. Three gauges describe the current world. One clock counts down.</p>'+
     '<h3>Forward travel pays</h3><p>This action earns <strong>'+num(D.pilot[0].dx*100)+' cm</strong>. With no discount, all 256 rewards add up to the distance at the horn.</p>')+
     action('Does this count?','Rear foot draws '+num(z[2])+' and receives 1.00. Training uses the raw draw’s density.'))
}

const paints=['#70dcae','#b5a0ff','#4fd9ff','#ff9956']
const worlds=['Earth','Moon','Ice','Weak leg']
function bands(title,rows,prefix){
  return '<h3>'+title+'</h3>'+Array.from({length:6},(_,j)=>{
    let segments='',prev=0
    for(let k=1;k<=rows.length;k++){
      const value=rows[prev][j]
      if(k===rows.length||rows[k][j]!==value){
        segments+='<i style="width:'+100*(k-prev)/rows.length+'%;background:'+paints[value]+'"></i>'
        prev=k
      }
    }
    return '<div class="tape"><span>Lane '+(j+1)+'</span><div class="lane">'+segments+'<b></b></div><span id="'+prefix+j+'"></span></div>'
  }).join('')
}
pages.practice=()=>shell('Can practice differ while exposure stays equal?',
  'Follow six training lanes. A coin can swap each fresh Earth and abnormal pair.',
  split(bands(badge(1)+' holds each setting',Array(256).fill(D.tape[0]),'fixed'),
        bands(badge(2)+' changes settings',D.tape,'switch'))+
    '<div id="counts" class="phases"></div>'+
    '<div class="actions"><button id="jump" class="blue">Next change</button><input type="range" style="width:37cqw" aria-label="Practice time" id="moment" min="0" max="255" value="0"><b id="stamp"></b>'+push('Check the update')+'</div>')

pages.ppo=()=>{
  const [a,j]=D.pilot
  const values=table(['Pilot','TD error','Next advantage','Advantage'],[a,j].map((r,i)=>[
    badge(i+1),sign(r.delta,3),sign(r.gae_next,3),'<b class="'+(r.gae>0?'mint':'orange')+'">'+sign(r.gae,3)+'</b>']))
  return shell('The same action gets opposite credit',
    'The two pilots share their first 38 decisions. Their worlds then diverge.',
    '<div style="margin-top:2.9cqw">'+values+'</div>'+
    split('<h3>Why the sign flips</h3><p>GAE adds 0.95 times the next advantage to today’s TD error. Future rewards change the estimate for decision 22.</p>',
          '<h3>How PPO limits the incentive</h3><p>After one training round Jolt’s density ratio reaches <strong>'+num(D.controls.ratio,3)+'</strong>. For this positive advantage the clipped term stops growing at <strong>1.20</strong>.</p>')+
    action('Compare algorithms','The ratio can still exceed 1.20. The actuator bound is a different limit.'))
}

pages.choice=()=>shell('Which learner will go farthest?',
  'Each gets 786,432 decisions in the same changing practice worlds.',
  '<div style="margin-top:2.6cqw">'+table(['Vote','Policy update','What gives the action credit?'],
    Object.values(names).map((m,i)=>[i+1,option(i+1,m),
        ['All remaining rewards','Remaining rewards minus the predicted value','One reward and the change in predicted value','Weighted TD errors with a clipped density ratio'][i]]),'method')+'</div>'+
    action('Race all four','One seed, one start, four controllers. Then we check five seeds.'))

pages.vote=()=>{
  const pre=D.results[3].points
  return shell('Choose the order of the Medley',
    'Points after four heats &emsp; '+roster.map((r,i)=>badge(i,r+' '+pre[i])).join('&emsp; '),
    '<div class="vote">'+[1,2].map((n,i)=>'<button data-option="'+n+'" aria-pressed="false" style="background-image:linear-gradient(transparent 20%,#020d1fe6 98%),url(artwork/'+(i?'start':'moon')+'.jpg)">'+
      '<b>'+n+' &nbsp; '+(i?'Ice first':'Moon first')+'</b><span>Earth, '+(i?'ice, Moon':'Moon, ice')+', then Earth</span></button>').join('')+'</div>'+
    action('Run the final','Both endings use the same starting body and the same controllers.'))
}

// The two advantages are observations from the same decision in the pilot.
// Sliding the ratio evaluates the course formula. No actor is updated.
function clipPlot(i){
  const a=D.pilot[i].gae
  const tone=i?'#ce95ff':'#4fd9ff'
  const xx=r=>107+480*(r-.4)/1.2
  const yy=r=>i?173-116*(r-.4)/1.2:57+116*(r-.4)/1.2
  const plateau=i?1.2:.8
  let s=mark(107,27,'Objective for this action',undefined,'start',23,700)
  for(let r of [.4,.8,1.0,1.2,1.6]){
    s+=rule(xx(r),44,xx(r),183,'#345279',1.5)+mark(xx(r),215,num(r,1),undefined,'middle',22)
  }
  for(let r of [.4,plateau,1.6]){
    s+=mark(92,yy(r)+7,sign(a*r,3),undefined,'end',21)
  }
  s+='<line x1="107" x2="587" y1="'+yy(.4)+'" y2="'+yy(1.6)+'" stroke="#dae6f4" stroke-width="3" stroke-dasharray="9 6"/>'
  for(const [p,q] of [[.4,plateau],[plateau,1.6]]){
    const apply=r=>i?Math.min(r,1.2):Math.max(r,.8)
    s+=rule(xx(p),yy(apply(p)),xx(q),yy(apply(q)),tone,6)
  }
  s+='<circle id="dot'+i+'" cx="'+xx(1)+'" cy="'+yy(1)+'" fill="#ffcd46" r="8" stroke="#051832" stroke-width="2"/>'
  return graphic(615,233,s,i?'A positive advantage stops gaining above 1.2':'A negative advantage stops gaining below 0.8')
}
pages.clipping=()=>{
  const side=i=>'<h3>'+badge(i+1)+'   /   Advantage '+sign(D.pilot[i].gae,5)+'</h3>'+clipPlot(i)+
    '<p id="terms'+i+'" class="clipterms"></p>'
  return shell('Where does PPO clip the incentive?',
    'Try a density ratio on two real advantages. The dotted line continues without clipping.',
    split(side(0),side(1))+
    '<p style="margin-top:1.2cqw;font-size:1.6cqw">Only Jolt’s starting ratio is measured. Drag to test alternatives. PPO takes the smaller of the two terms.</p>'+
    '<div class="actions"><button id="restoreRatio" class="blue">Jolt’s ratio</button>'+
    '<input type="range" min="400" max="1600" step="1" id="ratio" aria-label="New density divided by old density" style="width:37cqw">'+
    '<output id="density" for="ratio"></output>'+push('All chapters')+'</div>')
}
function wire(id,choose){
  if(id==='clipping'){
    const slider=$('ratio')
    const show=r=>{
      $('density').textContent='Ratio  '+num(r,3)
      const bounded=Math.max(.8,Math.min(1.2,r))
      D.pilot.forEach(({gae:a},i)=>{
        const objective=Math.min(a*r,a*bounded)
        const dot=$('dot'+i)
        dot.setAttribute('cx',107+480*(r-.4)/1.2)
        dot.setAttribute('cy',(i?173:57)+(i?-1:1)*116*(objective/a-.4)/1.2)
        $('terms'+i).textContent='min('+sign(a*r,5)+', '+sign(a*bounded,5)+') = '+sign(objective,5)
      })
    }
    slider.oninput=()=>show(+slider.value/1000)
    $('restoreRatio').onclick=()=>{
      slider.value=Math.round(1000*D.controls.ratio)
      show(D.controls.ratio)
    }
    $('restoreRatio').onclick()
  }
  if(id==='practice'){
    const update=()=>{
      const t=+$('moment').value,mat=D.tape[t]
      document.querySelectorAll('.lane b').forEach(x=>x.style.left=(t/256*100)+'%')
      mat.forEach((k,i)=>{ $('fixed'+i).textContent=worlds[D.tape[0][i]];$('switch'+i).textContent=worlds[k] })
      $('counts').innerHTML='<span>Each camp now has</span>'+worlds.map((w,i)=>'<span><i style="background:'+paints[i]+'"></i>'+mat.filter(v=>v===i).length+' '+w+'</span>').join('')
      $('stamp').textContent=(t/20).toFixed(2)+' s'
    }
    $('moment').oninput=update
    $('moment').onchange=()=>$('moment').blur()
    $('jump').onclick=()=>{ $('moment').value=D.transitions.find(k=>k>+$('moment').value)||0; update() }
    update()
  }
  if(id==='choice')document.querySelectorAll('tbody tr').forEach((row,i)=>row.onclick=()=>choose(i+1))
}


function avg(rows,key){
  return rows.reduce((tot,r)=>tot+r[key],0)/rows.length
}
function mark(x,y,text,fill='#c6dbf0',anchor='middle',size=21,bold=700){
  return '<text x="'+x+'" y="'+y+'" fill="'+fill+'" font-size="'+size+'" text-anchor="'+anchor+'" font-weight="'+bold+'">'+text+'</text>'
}
function rule(x,y,q,r,color='#32507a',width=1.3){
  return '<line x1="'+x+'" y1="'+y+'" x2="'+q+'" y2="'+r+'" stroke="'+color+'" stroke-width="'+width+'"/>'
}
function graphic(w,h,s,label){
  return '<svg class="plate" viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+label+'">'+s+'</svg>'
}
function curves(){
  const data=D.algorithm_summary,kinds=Object.keys(names)
  const low=Math.floor(Math.min(0,...data.map(r=>r.score))/10)*10,top=Math.ceil(Math.max(...data.map(r=>r.score))/10)*10
  const xx=r=>72+620*r/512, yy=m=>334-275*(m-low)/(top-low)
  let s=mark(72,27,'Distance score (m)','#c6dbf0','start',22)
  for(let m=low;m<=top;m+=10)s+=rule(72,yy(m),692,yy(m),m?'#355680':'#6f88a7',m?1.4:2)+mark(54,yy(m)+7,m,undefined,'end')
  for(let r of [0,128,256,384,512])s+=mark(xx(r),370,r)
  s+=mark(382,409,'Training rounds',undefined,'middle',22)
  kinds.forEach((kind,j)=>{
    let points=data.filter(r=>r.method===kind).sort((a,b)=>a.round-b.round)
    let tint=['#ff9158','#4fd9ff','#ce95ff','#8aefba'][j]
    s+='<polyline stroke="'+tint+'" stroke-width="4.8" stroke-linejoin="round" fill="none" points="'+points.map(r=>xx(r.round)+','+yy(r.score)).join(' ')+'"/>'
    for(let v of points)s+='<circle fill="'+tint+'" cx="'+xx(v.round)+'" cy="'+yy(v.score)+'" r="5.4"/>'
  })
  return graphic(724,424,s,'Average distance by training round over five fresh seeds')
}
pages.learn=()=>{
  if(!D.algorithm_summary)return fallback()
  const data=D.algorithm_summary.filter(r=>r.round===512)
  const wins=Object.values(names).map((m,i)=>{
    const result=data.find(v=>v.method===Object.keys(names)[i])
    return ['<span class="'+['orange','blue','purple','mint'][i]+'">'+m+'</span>',num(result.score)]
  })
  const base=D.cadence_seed?'<p>Frequent actor–critic updates earned <strong>'+num(avg(D.cadence_seed,'score'))+' m</strong> at 128 updates per round.</p>':''
  return shell('Four learners, five fresh seeds',
    'Each round adds 1,536 decisions. Fixed and changing races count equally.',
    split(curves(),table(['Learner','Mean (m)'],wins)+base,true)+
    action('Test exploration','PPO takes 120 gradient steps per round. The three original alternatives take one.'))
}

pages.spread=()=>{
  if(!D.noise)return fallback()
  const z=[...D.noise].sort((a,b)=>a.log_std-b.log_std)
  const best=z.reduce((a,b)=>a.deterministic>b.deterministic?a:b)
  return shell('How much initial motor noise helps?',
    'The six Gaussian scales keep learning. Only their initial spread differs.',
    '<div style="margin-top:3cqw">'+table(['Initial SD','Early commands<br>outside bounds','Final SD¹','Race with<br>sampling (m)','Race with<br>means (m)'],
      z.map(r=>[num(Math.exp(r.log_std),3),pct(r.sat_early,1),num(r.late,3),num(r.sampled),
        r===best?'<strong>'+num(r.deterministic)+'</strong>':num(r.deterministic)]))+'</div>'+
    '<p style="margin-top:2.7cqw">The best average with mean actions came from an initial spread of <strong>'+num(Math.exp(best.log_std),3)+'</strong>. One shared noise sequence per course and start tests sampling at deployment.</p>'+
    action('Return to the Cup','¹ Final SD averages the last 32 rounds. Each setting uses the same five seeds.'))
}

function seedPlot(metric){
  let rows=D.paired
  const limit=Math.max(5,Math.ceil(Math.max(...rows.map(r=>Math.abs(r[metric])))/5)*5)
  const x=v=>410+248*v/limit
  let s=mark(12,23,'Seed',undefined,'start',22)+mark(410,23,'Jolt minus Atlas (m)',undefined,'middle',22)
  for(let z of [-limit,0,limit])s+=rule(x(z),45,x(z),355,z?'#375678':'#9fb4ca',z?1.3:2.2)+mark(x(z),388,z>0?'+'+z:z)
  rows.forEach((r,i)=>{
    const y=64+i*39
    const v=r[metric],at=x(v),c=v>=0?'#ce95ff':'#4fd9ff'
    s+=mark(15,y+6,r.seed,undefined,'start',20)+rule(410,y,at,y,c,7)+'<circle cx="'+at+'" cy="'+y+'" fill="'+c+'" r="7"/>'
    s+=mark(at+(v>=0?13:-13),y+7,sign(v,1),c,v>=0?'start':'end',22,900)
  })
  return graphic(737,402,s,'Jolt minus Atlas difference in metres for each training seed')
}

pages.pairs=()=>{
  if(!D.paired)return fallback()
  const p=result('P')
  const who=D.results[choices.vote===2?5:4].points
  const winner=roster.filter((_,i)=>who[i]===Math.max(...who)).join(' and ')
  const vote=choices.champion?' The class backed '+roster[choices.champion-1]+'.':''
  return shell('Does switching practice help in a surprise race?',
    winner+' won the filmed Cup.'+vote+' The study compares only Atlas and Jolt.',
    split(seedPlot('P'),'<div class="strong">'+sign(p.mean)+' m</div><p>Mean gap across eight independently trained pairs.</p>'+
       '<h3>Jolt led in '+p.positive+' of 8 pairs</h3><p>Each pair ran 16 fresh starts under three surprises. The gaps range from '+sign(p.min,1)+' m to '+sign(p.max,1)+' m.</p>',true)+
    action('Reverse the race',compass))
}

function treatment(a,b,track,u,v){
  return '<div style="display:grid;grid-template-columns:21cqw 1fr;align-items:center;margin:.57cqw 0;font-size:1.76cqw;font-weight:800">'+
    '<span>'+track+'</span><div style="display:flex;text-align:center;color:#071831;line-height:3.12cqw">'+
    [[a,u],[b-a,v],[256-b,u]].map(([n,k])=>'<span style="width:'+100*n/256+'%;background:'+paints[k]+'">'+worlds[k]+'</span>').join('')+'</div></div>'
}
pages.mirror=()=>{
  if(!D.paired)return fallback()
  const {a,b}=D.results[2],w=result('W'),g=result('G'),t=result('T')
  return shell('Does the gap come from switching itself?',
   'Run each surprise in both directions. Compare with two races that stay in one world.',
   '<div style="display:grid;grid-template-columns:56.5cqw auto;gap:4.2cqw;margin-top:3.1cqw"><div>'+
   treatment(a,b,'Surprise',0,2)+treatment(a,b,'Reverse',2,0)+
   '<div style="height:1.6cqw"></div>'+treatment(a,b,'Fixed Earth',0,0)+treatment(a,b,'Fixed ice',2,2)+
   '<p class="fine" style="margin-top:1.9cqw">Each pair spends 256 decisions on Earth and 256 on ice. The same logic applies to the other two events.</p></div>'+
   '<div class="col"><p>Average Jolt minus Atlas gap</p>'+table(['Race pair','Mean (m)'],[['Changing',sign(w.mean)],['Fixed',sign(g.mean)],['<strong>Difference</strong>','<strong>'+sign(t.mean)+'</strong>']])+
   '<p class="fine">Across the three events and all eight pairs.</p></div></div>'+
   action('Swap controllers','What if the new controller inherits the other runner’s pose and momentum?'))
}

pages.swaplab=()=>{
  if(!D.absolute)return fallback()
  const gap=D.absolute.find(r=>r.event==='All' && r.direction==='Both')
  const c=result('C'),s=result('S'),t=result('T')
  let cells={}
  for(const d of ['A','J'])for(const k of ['A','J']){
    const items=D.cells.filter(r=>r.event==='All'&&r.donor===d&&r.controller===k)
    cells[d+k]=avg(items,'difference')
  }
  return shell('Which part travels with the controller?',
    'Each cell gives the change in distance from switching the physics, in metres.',
    split('<h3>Mean over both starting worlds</h3>'+table(['State from','Atlas drives','Jolt drives'],
      [[badge(1),sign(cells.AA),sign(cells.AJ)],[badge(2),sign(cells.JA),sign(cells.JJ)]])+
      '<p>The columns change the controller. The rows change the incoming state. Every cell subtracts its own unchanged twin.</p>',
      '<h3>Difference between the diagonals</h3>'+table(['Contribution','Mean (m)'],[['Controller',sign(c.mean)],['State',sign(s.mean)],['<strong>Total</strong>','<strong>'+sign(t.mean)+'</strong>']])+
      '<p>Average both orders of substitution. Each term gets half the interaction.</p>')+
    action('Test it again','Jolt’s controller gap moves from '+sign(gap.stay_controller)+' m without a change to '+sign(gap.change_controller)+' m with one.'))
}
pages.timing=()=>{
  if(!D.paired)return fallback()
  const cuts=[['After 2 s','initial'],['At restoration','end_change'],['2 s later','post'],['Recovery interval','recovery'],['At the horn','finish']]
  return shell('What changes after restoration?',
    'Every column measures a Jolt advantage in metres. Follow the change in the gap.',
    '<div style="margin-top:2.7cqw">'+table(['When','Controller','State','Total'],cuts.map(([name,t])=>
      [name,...['C','S','T'].map(k=>sign(result(k,t).mean,3))]))+'</div>'+
    action('All chapters','Recovery uses the value two seconds after restoration minus the value at restoration.'))
}
pages.walker=()=>{
  if(!D.walker_test)return fallback()
  const rows=D.walker_test, show=rows.find(r=>r.classroom===1)
  const old=['upright','shared','noise1','noise2','alternating'].map(tag=>rows.find(r=>r.name===tag))
  const labels=['Upright bonus 3','Shared legs','Fixed leg, 1× noise','Fixed leg, 2× noise','Early gait','New gait']
  return shell('A finish can hide a hop',
   'Each policy ran 100 new starts. Distance and support counts include falls.',
   '<div style="margin-top:1.9cqw">'+table(['Walker','Finishes','Mean (m)','Median changes','Full goal'],[...old,show].map((r,i)=>
      [labels[i],Math.round(100*r.finish),num(r.metres,1),num(r.median_changes,1),Math.round(100*r.goal)]))+'</div>'+
      action('All chapters','Full goal means 20 s upright, 50 m and 20 changes, including 4 in the last 5 s.'))
}
pages.finish=()=>{
  if(!D.paired)return fallback()
  const v=D.walker_test?.find(r=>r.classroom===1)
  const fresh=D.repeat_estimates?.find(r=>r.event==='All'&&r.cut==='finish'&&r.metric==='T')
  return deck('<div class="kicker">The verdict</div><h2>What did practice buy?</h2>'+
       '<p>Jolt trailed Atlas by <strong>'+num(-result('P').mean)+' m</strong> in the first surprise races. Its switching gain was <strong>'+sign(result('T').mean)+' m</strong>'+(fresh?' in eight pairs and <strong>'+sign(fresh.mean)+' m</strong> in sixteen new pairs':'')+'.</p>'+
       (v?'<p>The new walker finished <strong>'+Math.round(100*v.finish)+' of 100</strong> fresh starts and met the full gait goal on <strong>'+Math.round(100*v.goal)+'</strong>.</p>':'')+
       '<nav>'+button('Explore the evidence','menu','launch')+button('Home','home')+'</nav>','motor')
}
pages.evidence=()=>shell('Where the evidence comes from','Every race uses actions from a frozen neural policy and its own MuJoCo simulation.',
  split('<h3>Learning and evaluation</h3><p>The 12.8 s race study uses eight training trios. The four-method comparison uses five fresh seeds. The 20 s walker belongs to a separate experiment.</p>'+
    '<p>The Cup uses preselected starts. We chose the upside-down example after the study.</p>',
    '<h3>Credits</h3><p>Gymnasium provides the bodies. Stable-Baselines3 implements PPO in PyTorch. The project adds the physics schedules, comparison updates and controller exchanges.</p>'+
    '<p>The stadium combines supplied AI-assisted concept art with the actual joint geometry at each frame.</p>')+
    action('All chapters','<a href="../generated/figures/index.html" target="_blank" rel="noopener">Open the figure gallery and its source data</a>'))
pages.repeat=()=>{
  if(!D.repeat_estimates)return fallback()
  const pair=(k,first)=>first?result(k,'finish','Sleepy'):D.repeat_estimates.find(r=>r.event==='Sleepy'&&r.metric===k&&r.cut==='finish')
  const second=pair('T',false)
  const met=second.positive>=12&&second.mean>=1
  return shell('Would the rear-drive result repeat?',
    'We picked this event after seeing the first eight pairs. Then we locked a new test.',
    '<div style="margin-top:2.6cqw">'+table(['Change in the gap','First 8 (m)','New 16 (m)','New pairs above zero'],
     [['Earth → weak → Earth','TE'],['Weak → Earth → weak','TX'],['Both directions','T']].map(([title,k])=>{
       let u=pair(k,true),v=pair(k,false)
       return [title,sign(u.mean),sign(v.mean),v.positive+' / 16']
     }))+'</div>'+
    '<p style="margin-top:2.6cqw">For both directions together, we required a mean of at least 1 metre and at least 12 positive pairs. The new cohort <strong>'+(met?'met both criteria':'fell short of that rule')+'</strong>.</p>'+
    action('Watch the walker','Power returns in the middle of the second race. A larger gain can come from relief.'))
}

pages.gradient=()=>{
  if(!D.variance_seed)return fallback()
  const row=[0,128,512].map(t=>{
    const a=D.variance_seed.filter(r=>r.round===t)
    return [t,num(avg(a,'ratio'),3),a.filter(r=>r.ratio<1).length+' / 5']
  })
  return shell('Did the baseline steady the gradient?',
    'Freeze the actor and compute both estimates on the same 32 batches.',
    '<div style="margin-top:2.6cqw">'+table(['Training round','Mean variance ratio','Seeds with less variance'],row)+'</div>'+
    '<p style="margin-top:2.6cqw">Each ratio divides total gradient variance with the baseline by variance without it. The value prediction can help once it learns to predict the return.</p>'+
    action('All chapters','A ratio below one means a smaller spread. Race scores answer a separate question.'))
}
pages.settings=()=>{
  if(!D.components_seed)return fallback()
  let data=D.components_seed
  return shell('Which PPO settings mattered?',
    'Change one setting at a time. Keep the same five seeds and transition budget.',
    '<div style="margin-top:2.6cqw">'+table(['Change','Passes','GAE λ','Clip width','Score (m)'],
      [['Reference','reference'],['Less data reuse','one_pass'],['One-step target','td'],['Full return','returns'],['Wider clipping','wide']].map(([what,k])=>{
        const a=data.filter(r=>r.variant===k)
        return [what,a[0].passes,num(a[0].lam),num(a[0].width),num(avg(a,'score'))]
      }))+'</div>'+
    action('All chapters','A pass uses 12 minibatches of 128. All conditions use the same step size.'))
}
pages.gauges=()=>{
  if(!D.gauge_means)return fallback()
  return shell('What if the physics gauges go dark?',
    'Run each controller twice. In the second race, report Earth even when physics changes.',
    '<div style="margin-top:2.6cqw">'+table(['Controller','Action change','Gauges on (m)','Hidden (m)','Gain (m)'],
     roster.map((c,i)=>{let r=D.gauge_means.find(v=>v.camp===c&&v.world==='all')
       return [badge(i),num(r.response,3),num(r.live),num(r.masked),sign(r.gain)]}))+'</div>'+
    '<p style="margin-top:2.7cqw">The first affected command starts from exactly the same pose. We average its absolute change across six motors. Subsequent differences accumulate during the run.</p>'+
    action('All chapters','Blitz’s gauge weights start at zero. All Earth inputs keep them there.'))
}
pages.transfer=()=>{
  if(!D.transfer_seed)return fallback()
  return shell('How far does the skill transfer?',
    'Frozen runners took 1,000 decisions in HalfCheetah-v5 with a rescaled clock.',
    '<div style="margin-top:2.6cqw">'+table(['Runner','Mean return','Travel (m)','Effort cost','Inverted (s)'],
      roster.map((c,i)=>{
        const rows=D.transfer_seed.filter(r=>r.camp===c)
        return [badge(i),...['score','metres','control_cost','inverted_s'].map(k=>num(avg(rows,k),1))]
      }))+'</div>'+
    '<p style="margin-top:2.7cqw">This environment rewards forward speed and charges for motor effort. Each score averages ten new starts per controller and eight training seeds.</p>'+
    action('All chapters','Training conditions and budgets differ from published benchmarks.'))
}

pages.tuning=()=>{
  const rank=D.grid.slice().sort((a,b)=>a.setting-b.setting)
  return shell('How we chose the PPO settings',
   'Each setting used two seeds, eight starts and equal weight for both track types.',
   '<div style="margin-top:2.2cqw">'+table(['Learning rate','Clip width','256 rounds (m)','512 rounds (m)'],
    rank.map(x=>{
      const next=D.advance.find(r=>r.setting===x.setting)
      return [num(x.rate,4),num(x.width,1),num(x.score),next?num(next.score):'—']
    }))+'</div><p style="margin-top:2cqw">The two best settings continued with the same optimizer. Width <strong>0.2</strong> won the shared search. The separate Jolt comparison chose width <strong>0.1</strong>.</p>'+
   action('All chapters','The final race uses all eight fresh training trios at round 1,024.'))
}
pages.rates=()=>{
  if(!D.mc_extended_test)return fallback()
  return shell('Did the first search give up too soon?',
    'Both Monte Carlo methods picked the largest rate. We tried three higher ones.',
    '<div style="margin-top:2.4cqw">'+table(['Method','Chosen rate','New score (m)','Pairs ahead of PPO'],
      ['MC','Baseline','PPO'].map(k=>{
        const rows=D.mc_extended_test.filter(x=>x.method===k)
        return [names[k],String(rows[0].rate),num(avg(rows,'score')),k==='PPO'?'—':rows.filter(x=>x.gap>0).length+' / 5']
      }))+'</div>'+
      '<p style="margin-top:2.8cqw">The original tuning data chose the rates. We kept PPO fixed, then trained five fresh sets of policies and tested twelve new starts.</p>'+
      action('All chapters','This follow-up is separate from the original four-method comparison.'))
}
pages.reward=()=>{
  if(!D.credit_spread)return fallback()
  const measure=(arm,k)=>D.credit_spread.find(x=>x.objective===arm&&x.group==='overall'&&x.metric===k)
  const g=measure('upright','gap_score')
  return shell('Should upside-down metres count?',
    'Eight new trios trained under three different rewards. We scored every policy twice.',
    '<div style="margin-top:2.2cqw">'+table(['Training reward','Distance (m)','Credited (m)','Inverted (s)'],
      [['Distance','distance'],['Distance less effort','effort'],['Upright credit','upright']].map(([title,k])=>
      [title,...['metres','score','inverted'].map(metric=>num(measure(k,metric).mean))]))+'</div>'+
      '<p style="margin-top:2.7cqw">Withholding forward credit while inverted changed the credited score by <strong>'+sign(g.mean)+' m</strong> on average. It improved in '+g.positive+' of 8 pairs. Backward steps still count against the runner.</p>'+
      action('All chapters','The Cup always uses full distance. Only this study changes the reward.'))
}
pages.friction=()=>{
  if(!D.grip||!D.walker_test)return fallback()
  const walk=D.walker_test.find(r=>r.classroom===1)
  const lookup=(n,i,v)=>D.grip.find(x=>x.name===n&&x.round===i&&x.case===v)
  const val=(n,i,k)=>Math.round(lookup(n,i,k).finish*30)+' / 30'
  return shell('Two feet, two kinds of grip',
    'Live uses 0.9 right and 1.9 left. The current Gymnasium model uses 1.9 on both.',
    '<div style="margin-top:2.2cqw">'+table(['20 s finishes','Original','Both high','Both low','Reversed'],
      [['Shared actor','shared',256],['Upright bonus 3','upright',512],['New walker',walk.name,walk.round]].map(([name,n,i])=>
       [name,...['original','equal_high','equal_low','reversed'].map(k=>val(n,i,k))]))+'</div>'+
      '<p style="margin-top:2.5cqw">Each frozen controller encountered the same thirty starts. Grip changed only at deployment. A finish can still be a hop.</p>'+
      action('All chapters','The 100-start finish test keeps the original body.'))
}
pages.trainagain=()=>{
  const rows=D.walker_forks_summary
  if(!rows)return fallback()
  const r=k=>rows.find(x=>x.metric===k)
  const delta=r('difference_goal')
  return shell('Can we train another good walker?',
    'Eight new parents. Both continuations use the same first rollout and a fresh optimizer.',
    '<div style="margin-top:2.6cqw">'+table(['Training','Finish rate','Full goal rate','≥95 goals in 100'],
    [['Parent at 1,024','parent'],['480 more at 0.0001','constant'],['480 more at 0.00003','reduced']].map(([label,k])=>
      [label,num(r(k+'_finish').mean,1)+'%',num(r(k+'_goal').mean,1)+'%',r(k+'_goal').passed+' / 8']))+'</div>'+
    '<p style="margin-top:2.6cqw">Reducing the learning rate changed full successes by <strong>'+sign(delta.mean,1)+'</strong> per 100 starts on average. It helped '+delta.positive+' of eight seeds. We kept every endpoint.</p>'+
    action('All chapters','This test starts from scratch. The selected classroom gait is separate.'))
}
pages.banks=()=>{
  const rows=D.bank_check
  if(!rows)return fallback()
  const r=rows.find(x=>x.event==='Sleepy'&&x.metric==='T')
  return shell('Did different starts explain the change?',
     'We ran both groups on each other’s starts after the replication. No further learning.',
     '<div style="margin-top:2.6cqw">'+table(['Sleepy Leg gain','First 16 starts','New 32 starts'],
       [['First 8 pairs',sign(r.old_old)+' m',sign(r.old_new)+' m'],['New 16 pairs',sign(r.new_old)+' m',sign(r.new_new)+' m']])+'</div>'+
     '<p style="margin-top:2.5cqw">Average the two vertical gaps. Changing policies accounts for <strong>'+sign(r.cohort)+' m</strong>. The horizontal gaps attribute <strong>'+sign(r.starts)+' m</strong> to the starts, including timing.</p>'+
     action('All chapters','This explains the measured difference between two tests. It reuses both groups.'))
}
pages.reliable=()=>{
  if(!D.reliability)return fallback()
  const rows=D.reliability
  return shell('Does one foot really take over?',
    'One frozen walker. Count a lead only if it lasts one, four or eight consecutive decisions.',
    '<div style="margin-top:2.3cqw">'+table(['Starting noise','Finish','1 sample','4 samples','8 samples'],
      rows.map(r=>[r.n===500?'Standard, 500':'Paired 100, '+r.gain+'×',r.finish,r.goal1,r.goal4,r.goal8]))+
    '</div><p style="margin-top:2cqw">The last three columns count full gait successes. The paired rows reuse the first 100 starts above and scale their initial deviations.</p>'+
    action('All chapters','The original 100-start test stays separate.'))
}
pages.lengths=()=>{
  if(!D.lengths)return fallback()
  const rows=D.lengths.filter(r=>r.name==='Biped')
  return shell('How long can the walker keep going?',
    'The same 20 starts at each duration. One continuous simulation per start, with no restarts.',
    '<div style="margin-top:2cqw">'+table(['Deadline','Up at 20 s','Finish','Mean travel','Median changes'],
      rows.map(r=>[r.seconds+' s',r.through_20s+' / 20',r.finish+' / 20',num(r.metres,1)+' m',num(r.changes,1)]))+
    '</div><p style="margin-top:1.8cqw">The athlete sees the fraction of time left. A new deadline changes that input as soon as the first step ends.</p>'+
    action('All chapters','Every duration uses the same policy trained for 20 seconds.'))
}
pages.longer=()=>{
  if(!D.endurance_overall)return fallback()
  const d=D.endurance_overall,end=Math.max(...d.map(x=>x.epoch))
  const metric=(n,epoch)=>d.find(x=>x.camp===n&&x.epoch===epoch).metres
  return shell('What changed in the 20-second exhibition?',
    'Six 400-step races per round. Three training seeds, five Live events and twenty new starts.',
    '<div style="margin-top:2.5cqw">'+table(['Runner','Round 512 (m)','Chosen round '+end+' (m)','Difference (m)'],
    roster.map((c,i)=>[badge(i),num(metric(c,512)),num(metric(c,end)),sign(metric(c,end)-metric(c,512))]))+
    '</div><p style="margin-top:2.5cqw">The shared round was chosen using eight other starts. Training beyond round 512 also reduced the learning rate, so their effects cannot be separated.</p>'+
    action('All chapters','Longer Live races reuse the 20-second policies with a rescaled clock.'))
}

window.RACE={pages,events,order,cup,choices,branch,wire}
})()

