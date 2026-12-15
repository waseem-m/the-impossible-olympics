"use strict";
(()=>{
  const $=id=>document.getElementById(id),index=window.LATE;
  const player=$("cinema"),q=new URLSearchParams(location.search);
  if(!index?.keys?.length){
    $("verdict").textContent="Please unpack the complete exhibition before opening this file.";
    return;
  }
  const choices=[index.film,...index.keys],dist=[-1,...index.levels.slice().reverse()];
  const heat=$("heat"),who=$("athlete"),delay=$("delay"),seek=$("seek");
  const folder=document.querySelector('script[src$="late/index.js"]').src.replace(/index\.js$/,"");
  let ctl=q.get("from")==="40"?40:12;
  who.value=q.get("athlete")==="walk"?"walk":"cat";
  for(const k of choices)heat.append(new Option((k===index.film?"Film · ":"")+k,String(k)));
  heat.value=String(choices.includes(+q.get("start"))?+q.get("start"):index.film);
  delay.value=String(q.has("cm")&&dist.includes(+q.get("cm"))?dist.indexOf(+q.get("cm")):3);
  if(index.keys.length>2)$("edition").textContent="Development demonstration";
  const cache=new Map();
  let turn=0,tape=null,track=null,frame=0,playing=false,animation=0,last=0,clock=0;
  const seconds=n=>n.toFixed(3)+" s";
  const metres=m=>m<0?"Never":(m/100).toFixed(1)+" m";
  function load(){
    pause();
    turn++;
    const token=turn,task=who.value,k=+heat.value,id=task+"-"+k;
    track=tape=null;
    player.inert=true;
    $("verdict").textContent="Loading the recorded approach…";
    $("race").innerHTML="";
    const accept=data=>{
      if(token!==turn)return;
      if(!data||data.key!==k||data.task!==task||data.source!==index.actors[task]){
        $("verdict").textContent="No matching recording. Please select another start.";
        return;
      }
      tape=data;
      cache.set(id,data);
      player.inert=false;
      select();
    };
    if(cache.has(id)){accept(cache.get(id));return;}
    const tag=document.createElement("script");
    tag.src=folder+id+".js";
    tag.onload=()=>{const saved=window.CHANGE_TAPE;tag.remove();accept(saved);};
    tag.onerror=()=>{tag.remove();accept(null);};
    document.body.append(tag);
  }
  function overview(){
    const g=index.stats.filter(r=>r.task===tape.task&&r.initial===ctl);
    $("origin").textContent="Each distance uses the same "+index.keys.length+" "+(index.keys.length>2?"comparison":"practice")+" starts. The filmed example is separate. Click a distance to replay that switch.";
    const cells=$("cells");
    cells.replaceChildren();
    for(const cm of index.levels.concat([-1])){
      const r=g.find(x=>x.threshold_cm===cm);
      const b=document.createElement("button");
      b.setAttribute("aria-pressed",String(cm===track.limit));
      b.innerHTML='<span>'+metres(cm)+'</span><b>'+r.jumps+' / '+r.n+'</b><span class="bar"><i style="width:'+100*r.jumps/r.n+'%"></i></span>';
      b.onclick=()=>{delay.value=String(dist.indexOf(cm));select();};
      cells.append(b);
    }
    const stat=g.find(s=>s.threshold_cm===track.limit);
    const did=stat.response===1?"start":"starts";
    $("means").textContent=stat.threshold_cm<0?"Blue keeps the same reading as "+(ctl===12?"orange":"purple")+" throughout the first approach.":
      "Compared with keeping the "+ctl+" cm reading, blue gained "+stat.gains+" jumps, lost "+stat.lost+" and tied "+stat.ties+". The motors changed before contact on "+stat.response+" "+did+".";
  }
  function select(){
    const cm=dist[+delay.value];
    $("value").textContent=metres(cm);
    $("truth").setAttribute("aria-pressed",String(ctl===12));
    $("trick").setAttribute("aria-pressed",String(ctl===40));
    if(!tape)return;
    track=threeLanes.change(tape,ctl,cm);
    const l=track.lanes[1];
    seek.max=String(track.n-1);
    $("weights").textContent=tape.source;
    $("cue").disabled=l.cue<0||l.cue>=track.n;
    $("change").disabled=l.switchAt<0||l.switchAt>=track.n;
    const sight=l.actual===null?"":Math.abs(l.actual).toFixed(2)+" m "+(l.actual>=0?"before":"past")+" the centre";
    $("timing").textContent=cm<0?"No change requested. The blue copy repeats a constant control.":l.switchAt<0?"The new reading never reached the policy.":
      "The reading changed at "+seconds(l.switchTime)+", "+sight+". "+(l.beforeHit?"":"The runner had already touched the obstacle.");
    $("place").textContent=cm<0?"The middle copy keeps the original reading throughout the first approach.":cm===360?
      "The very first reading is already updated. The middle copy should match the other copy with that reading.":
      "The dashed line marks the requested switch. Blue updates at the first control step on or past that line.";
    overview();
    move(0);
    try{history.replaceState(null,"",location.pathname+"?athlete="+tape.task+"&start="+tape.key+"&from="+ctl+"&cm="+cm);}catch(_){}
  }
  function draw(){
    const l=track.lanes[1],done=frame===track.n-1,rate=+$("speed").value;
    $("race").innerHTML=threeLanes.draw(track,frame,tape.key,done,rate);
    $("play").textContent=playing?"Pause":done?"Replay":"Play";
    seek.value=String(frame);
    const who=ctl===12?"orange":"purple";
    let call="All three approach the same physical obstacle. Compare blue with "+who+".";
    if(track.limit<0)call="No switch. The blue copy has the "+ctl+" cm reading used by "+who+".";
    else if(done){
      const first=track.delta===1?"The new reading saved the jump.":track.delta===-1?"The new reading cost a jump.":l.jump?"Both jumps count.":"Neither jump counts.";
      const what=l.switchAt<0?"No switch occurred.":l.first===null?"No motor change was detected before contact.":"The first motor difference before contact was at "+seconds(l.first)+".";
      call="<strong>"+first+"</strong> Blue compared with "+who+". "+what;
    }else if(l.switchAt>=0&&frame>=l.switchAt){
      call="<strong>Blue now reads "+l.after+" cm.</strong> "+(l.beforeHit?"Follow the trailing foot.":"It had already hit the bar.")+" Did the new reading change the result?";
    }else if(l.cue>=0&&frame>=l.cue)call="Blue and "+who+" have the same "+ctl+" cm reading. Look for the gold signal at the switch.";
    if($("verdict").innerHTML!==call)$("verdict").innerHTML=call;
  }
  function pause(){
    playing=false;
    cancelAnimationFrame(animation);
  }
  function move(next){
    if(!track)return;
    pause();
    frame=Math.max(0,Math.min(track.n-1,next));clock=frame/50;draw();
  }
  function tick(t){
    if(!playing||!track)return;
    clock+=Math.max(0,Math.min(.15,(t-last)/1000))*Number($("speed").value);
    last=t;
    const now=Math.min(track.n-1,Math.floor(clock*50));
    if(now>=track.n-1)playing=false;
    if(now!==frame||!playing){frame=now;draw();}
    if(playing)animation=requestAnimationFrame(tick);
  }
  function play(){
    if(!track)return;
    if(playing){pause();draw();return;}
    if(frame===track.n-1)move(0);
    playing=true;last=performance.now();draw();
    animation=requestAnimationFrame(tick);
  }
  heat.onchange=who.onchange=load;
  delay.oninput=select;
  $("truth").onclick=()=>{ctl=12;select();};
  $("trick").onclick=()=>{ctl=40;select();};
  $("show").onclick=()=>{move(0);play();};
  $("play").onclick=play;
  $("cue").onclick=()=>{if(track)move(track.cue);};
  $("change").onclick=()=>{if(track)move(track.lanes[1].switchAt);};
  $("focus").onclick=()=>{if(track)move(track.closest);};
  $("score").onclick=()=>{if(track)move(track.n-1);};
  $("reveal").onclick=()=>{
    const chart=$("charts");chart.hidden=!chart.hidden;
    $("reveal").setAttribute("aria-expanded",String(!chart.hidden));
    $("reveal").textContent=chart.hidden?"Reveal results":"Hide results";
  };
  $("speed").onchange=()=>{if(track)draw();};
  seek.oninput=()=>move(+seek.value);
  $("big").hidden=!player.requestFullscreen;
  $("big").onclick=()=>{if(document.fullscreenElement)document.exitFullscreen?.();else player.requestFullscreen?.().catch(()=>{});};
  document.addEventListener("keydown",ev=>{
    if(!track||ev.altKey||ev.ctrlKey||ev.metaKey||["SELECT","INPUT","BUTTON","A"].includes(ev.target.tagName))return;
    if(ev.code==="ArrowLeft"||ev.code==="ArrowRight"){ev.preventDefault();move(frame+(ev.code==="ArrowLeft"?-1:1));}
    else if(ev.code==="Space"&&!ev.repeat){ev.preventDefault();play();}
    else if(ev.code==="KeyF"&&!ev.repeat)$("big").onclick();
  });
  load();
})();
