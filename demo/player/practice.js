"use strict";
(()=>{
  const get=id=>document.getElementById(id);
  const data=window.PRACTICE;
  const params=new URLSearchParams(location.search);
  const rounds=get("practice"), time=get("time");
  const modes=["physical","middle","sensor"];
  let task=params.get("body")==="walk"?"walk":"cat",mode=modes.includes(params.get("mode"))?params.get("mode"):modes[0];
  let clip,db,limit,frame=0,lens=false,paused=true,counter=0,request=0,now=0,fresh=true;
  function display(){
    get("track").innerHTML=fieldView.draw(db,clip,frame,lens);
    time.value=frame;
    get("lens").setAttribute("aria-pressed",String(lens));
    get("lens").textContent=lens?"Full body":"Foot camera";
    get("play").textContent=paused?(frame>=limit?"Replay":"Play"):"Pause";
  }
  function seek(at,restart=false){
    request++;paused=true;
    frame=Math.max(0,Math.min(limit,at));
    counter=frame/100;fresh=restart;
    display();
  }
  function advance(t,ref){
    if(ref!==request||paused)return;
    counter+=Math.max(0,Math.min(.15,(t-now)*.001))*Number(get("rate").value);
    now=t;
    frame=Math.min(Math.round(counter*100),limit);
    paused=frame>=limit;
    display();
    if(!paused)requestAnimationFrame(next=>advance(next,ref));
  }
  function play(){
    if(!paused){seek(frame);return;}
    if(fresh||frame>=limit){frame=0;counter=0;}
    fresh=false;paused=false;now=performance.now();display();
    const ref=++request;
    requestAnimationFrame(t=>advance(t,ref));
  }
  const verdict=l=>l.jump?"verified jump":l.hit?"contact":l.clean?"clean pass only":"no pass";
  const f=n=>Number(n).toFixed(1);
  function plot(steps,pos){
    const series=[["c","#5fdeff"],["b","#57f2c6"],["a","#ff8755"]];
    const top=Math.max(60,Math.ceil(Math.max(...steps.flatMap(s=>series.map(([k])=>Number(s[k]))))/20)*20);
    const x=i=>40+227*i/(steps.length-1),y=v=>136-Number(v)*126/top;
    let svg='<svg viewBox="0 0 344 169" xmlns="http://www.w3.org/2000/svg" font-family="Lato,Arial,sans-serif" font-size="13" font-weight="700">';
    for(let n=0;n<=top;n+=20){
      svg+='<path d="M40 '+y(n)+'H267" stroke="#314f72"/><text x="29" y="'+(y(n)+4)+'" text-anchor="end" fill="#a9c0da">'+n+'</text>';
    }
    svg+='<path d="M'+x(pos)+' 6 V139" stroke="#ffca39" stroke-width="2" stroke-dasharray="3 3"/>';
    for(const [k,col] of series){
      const points=steps.map((s,i)=>[x(i),y(s[k])].join(",")).join(" ");
      svg+='<polyline fill="none" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" stroke="'+col+'" points="'+points+'"/>';
      for(let i=0;i<steps.length;i++)svg+='<circle cx="'+x(i)+'" cy="'+y(steps[i][k])+'" r="'+(i===pos?5:2.1)+'" fill="'+col+'" stroke="#0e2443" stroke-width=".9"/>';
    }
    const labels=series.map(([k,c])=>({text:f(steps[pos][k]),y:y(steps[pos][k]),c})).sort((a,b)=>a.y-b.y);
    let min=13;
    for(const label of labels){
      label.y=Math.max(label.y,min);
      min=label.y+16;
    }
    const adjust=Math.max(0,min-157);
    for(const label of labels){
      svg+='<text x="337" y="'+(label.y+4-adjust)+'" text-anchor="end" font-size="15" fill="'+label.c+'">'+label.text+'</text>';
    }
    svg+='<g fill="#a9c0da"><text x="39" y="159">0</text><text x="154" y="159" text-anchor="middle">PPO updates</text><text x="267" y="159" text-anchor="end">'+steps.at(-1).updates+'</text></g></svg>';
    get("chart").innerHTML=svg;
    get("chart").setAttribute("aria-label","Mean marker gaps in cm at 12, 26 and 40 cm. "+["a","b","c"].map(k=>f(steps[pos][k])).join(", ")+".");
  }
  function select(i,jump=false){
    db=data[task];
    const last=db.steps.length-1;
    rounds.max=last;i=Math.max(0,Math.min(last,Math.round(i)));rounds.value=i;
    const step=db.steps[i],lanes=step.lanes;
    const fixed=mode==="sensor",mid=mode==="middle";
    const a=mid?lanes.mid:lanes.high,b=fixed?lanes.under:lanes.low;
    clip={cm:mid?26:40,lanes:[a,b],physical:!fixed};
    for(const id of ["cat","walk",...modes])get(id).setAttribute("aria-pressed",String(id===mode||id===task));
    for(const id of ["first","prev"])get(id).disabled=i===0;
    for(const id of ["more","last"])get(id).disabled=i===last;
    const stop=Math.max(...clip.lanes.flatMap(l=>[l.passed,l.land,l.impact,l.cross]));
    limit=Math.min(Math.max(...clip.lanes.map(l=>l.poses.length-1)),Math.max(150,stop+43));
    time.max=limit;
    const bar=a.cross>=0?a.cross:a.impact>=0?a.impact:limit;
    get("cross").textContent=a.cross>=0?"At bar":a.impact>=0?"Contact":"End";
    get("cross").onclick=()=>seek(bar);
    const hit=Math.min(...[a,b].map(l=>l.impact<0?Infinity:l.impact));
    get("collision").hidden=hit>limit;
    get("collision").onclick=()=>{if(hit<=limit){lens=true;seek(hit);}};
    get("updates").textContent=step.updates+" updates";
    get("count").textContent=Number(step.decisions).toLocaleString("en-US")+" extra decisions";
    get("clip").innerHTML="<b>81001 &nbsp; / &nbsp; Filmed start</b> &nbsp; Blue · "+verdict(a)+" &nbsp; / &nbsp; Orange · "+verdict(b)+". "+
        (i===0?"The initial controller ignores height.":fixed?"Only orange gets the wrong reading.":"Each runner gets its actual height.");
    get("explain").textContent=step.up+" of "+step.n+" starts rose by at least 1 cm at both steps. "+step.triple+" cleared all three real heights.";
    get("tally").innerHTML=["Correct reading","Told 12 cm"].map((name,j)=>"<div><span>"+name+"</span><strong>"+(j?step.under:step.high)+" / "+step.n+"</strong></div>").join("");
    get("source").textContent="Practice series   /   "+step.source+"   /   Starts 92201–92224   /   SHA-256 "+step.hash;
    plot(db.steps,i);
    seek(jump?bar:frame,jump||fresh);
  }
  for(const id of ["cat","walk"])get(id).onclick=()=>{task=id;select(Number(rounds.value),true);};
  for(const id of modes)get(id).onclick=()=>{mode=id;select(Number(rounds.value));};
  rounds.oninput=()=>select(Number(rounds.value));
  get("first").onclick=()=>select(0);
  get("last").onclick=()=>select(db.steps.length-1);
  get("prev").onclick=()=>select(Number(rounds.value)-1);
  get("more").onclick=()=>select(Number(rounds.value)+1);
  get("again").onclick=()=>seek(0);
  get("play").onclick=play;
  get("lens").onclick=()=>{lens=!lens;display();};
  time.oninput=()=>seek(Number(time.value));
  window.addEventListener("keydown",e=>{
    if(e.code==="Space"&&!e.repeat&&!["BUTTON","SELECT","A"].includes(e.target.tagName)){
      e.preventDefault();play();
    }
  });
  const start=params.get("updates")||"0";
  const at=start==="last"?data[task].steps.length-1:data[task].steps.findIndex(s=>s.updates===start);
  select(at,true);
  if(params.get("at")==="impact")get("collision").onclick();
})();

