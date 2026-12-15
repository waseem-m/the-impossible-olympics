"use strict";
(()=>{
  const $=id=>document.getElementById(id),index=window.COURSES,q=new URLSearchParams(location.search);
  const field=$("race"),screen=$("screen"),body=$("body"),other=$("other"),role=$("runner");
  const view=$("camera"),speed=$("speed"),level=$("level"),key=$("heat"),seek=$("seek");
  const folder=document.querySelector('script[src$="courses/index.js"]').src.replace(/index\.js$/,"");
  if(!index?.keys?.length){
    $("status").textContent="Missing index. Please open the complete extracted programme.";
    return;
  }
  const pool=index.keys;
  for(const n of pool)key.append(new Option(String(n),String(n)));
  key.value=String(pool.includes(+q.get("key"))?+q.get("key"):pool[0]);
  body.value=q.get("task")==="walk"?"walk":"cat";
  level.value=q.get("level")==="varied"?"varied":"high";
  role.value=q.get("role")==="teach"?"teach":"race";
  const pairs=["Tall","Fixed","LowCue","other"],views=["race","blue","orange","solo0","solo1"];
  other.value=pairs.includes(q.get("vs"))?q.get("vs"):"Tall";
  view.value=views.includes(q.get("camera"))?q.get("camera"):"race";
  field.innerHTML=seven.definitions(k=>folder+k+".jpg")+'<g id="lanes"></g>';
  const canvas=$("lanes"),allow=index.practice;
  $("origin").textContent=allow?
    "Three practice starts. The film key is 81001. Start 92001 includes a selected seven-jump biped example.":
    "Every one of the 100 comparison starts is available. All outcome and pose records match the frozen evaluation.";
  let scene=null,group=null,frame=0,running=false,last=0,t=0,animation=0,series=0,choice=null,peek=false;
  const buttons=[],loading=new Map(),colour=["Blue","Orange"];
  const canReplay=b=>b.seen>=0;
  const url=()=>{
    if(!group)return;
    const values=new URLSearchParams({task:body.value,level:level.value,key:key.value,role:role.value,vs:other.value,camera:view.value});
    try{history.replaceState(null,"",location.pathname+"?"+values.toString());}catch(_){}
  };
  function data(id){
    if(window.SEVEN?.[id])return Promise.resolve(window.SEVEN[id]);
    if(loading.has(id))return loading.get(id);
    const p=new Promise((resolve,reject)=>{
      const tag=document.createElement("script");
      tag.src=folder+id+".js";
      tag.onerror=()=>{tag.remove();reject(Error("Missing course"));};
      tag.onload=()=>{tag.remove();window.SEVEN?.[id]?resolve(window.SEVEN[id]):reject(Error("Unknown course"));};
      document.body.append(tag);
    });
    loading.set(id,p);
    p.then(()=>loading.delete(id),()=>loading.delete(id));
    return p;
  }
  function columns(){
    const grid=$("jumps");
    grid.replaceChildren();
    buttons.length=0;
    for(const [k,m] of scene.lanes[0].marks.entries()){
      const label=document.createElement("div");
      label.className="place";
      label.innerHTML="<i>"+(k+1)+"</i>"+m.cm+" cm";
      grid.append(label);
      for(const [j,l] of scene.lanes.entries()){
        const b=document.createElement("button"),z=l.marks[k];
        b.className=j?"orange":"blue";
        b.setAttribute("aria-label",colour[j]+", hurdle "+(k+1)+" at "+m.x+" metres, "+m.cm+" centimetres");
        b.onclick=()=>focus(j,k);
        b.title="Show "+colour[j].toLowerCase()+" at "+m.x+" m";
        grid.append(b);
        buttons.push({b,j,k,z});
      }
    }
  }
  function reveal(){
    if(!scene)return;
    const visible=peek||frame===1000;
    $("reveal").setAttribute("aria-pressed",String(visible));
    $("reveal").textContent=visible?"Hide":"Results";
    $("reveal").disabled=frame===1000;
    for(const {b,j,k,z} of buttons){
      const desc=seven.decision(z,visible?1000:frame);
      const shown=visible||desc==="Jump"||desc==="Hit";
      b.disabled=visible&&!canReplay(z);
      const call=shown?desc:colour[j];
      if(b.textContent!==call)b.textContent=call;
      if(b.dataset.call!==desc)b.dataset.call=desc;
      const marked=String(Boolean(choice&&choice.j===j&&choice.k===k));
      if(b.getAttribute("aria-pressed")!==marked)b.setAttribute("aria-pressed",marked);
    }
  }
  function caption(){
    const a=scene.lanes[0],b=scene.lanes[1];
    if(frame===1000){
      const end=(lane,j)=>colour[j]+" "+lane.jumps+"/7 · "+(lane.finish?"finished":"fell at "+lane.duration.toFixed(2)+" s");
      return "<b>"+end(a,0)+"</b> &nbsp; / &nbsp; "+end(b,1)+". Choose any recorded approach for a closer look.";
    }
    if(choice){
      const {j,k}=choice,l=scene.lanes[j],m=l.marks[k];
      let msg=colour[j]+" · hurdle "+(k+1)+" at "+m.x+" m. ";
      if(m.seen<0)return msg+"This runner never saw the hurdle. The clock is at its final pose.";
      msg+="Solid "+m.cm+" cm bar, "+m.read+" cm reading. ";
      if(m.touch>=0&&frame>=m.touch)return msg+"<b>Contact.</b> No jump credit.";
      if(m.jump&&frame>=m.credit)return msg+"<b>Verified.</b> "+m.flight.toFixed(3)+" s in flight. Peak floor gap "+(m.gap*100).toFixed(1)+" cm.";
      if(frame<m.seen)return msg+"Watch when the reading first appears.";
      return msg+"Current floor gap "+Math.max(0,100*seven.pose(l,frame).floor).toFixed(1)+" cm.";
    }
    if(scene.data.sources.race===scene.data.sources.teach&&other.value==="other")
      return "One checkpoint filled both roles here. These are identical replays.";
    if(other.value==="other")return "Two finalists see the true heights. The race role favours seven jumps. The height role favours a graded response.";
    return "Blue sees the actual height. Orange always reads "+b.constant+" cm. Same policy and start. After their commands diverge the next approaches can differ too.";
  }
  function draw(){
    if(!scene)return;
    canvas.innerHTML=seven.draw(scene,frame,+speed.value);
    seek.value=String(frame);
    $("play").textContent=running?"Pause":frame===1000?"Replay":"Play";
    const msg=caption();
    if($("status").innerHTML!==msg)$("status").innerHTML=msg;
    reveal();
  }
  function stop(){
    running=false;cancelAnimationFrame(animation);
  }
  function move(i){
    if(!scene)return;
    stop();frame=Math.max(0,Math.min(1000,i));t=frame/50;draw();
  }
  function loop(now){
    if(!scene||!running)return;
    t+=Math.max(0,Math.min((now-last)*.001,.16))*Number(speed.value);
    last=now;
    const f=Math.min(1000,Math.floor(t*50+1e-7));
    if(f===1000||(choice&&f>=choice.until))running=false;
    if(f!==frame||!running){frame=f;draw();}
    if(running)animation=requestAnimationFrame(loop);
  }
  function play(){
    if(!scene)return;
    if(running){stop();draw();return;}
    if(frame===1000){choice=null;move(0);}
    if(choice&&frame>=choice.until)choice=null;
    last=performance.now();running=true;draw();
    animation=requestAnimationFrame(loop);
  }
  function camera(){
    if(!scene)return;
    scene.lens=view.value;
    scene.camera=seven.follow(scene.lanes,scene.cat,view.value);
    url();
  }
  function focus(j,k){
    if(!scene)return;
    const l=scene.lanes[j],m=l.marks[k];
    const at=Math.max(m.touch,m.passed,m.credit,m.cross);
    const until=Math.min(1000,at>=0?at+18:l.n-1);
    choice={j,k,until};
    view.value="solo"+j;speed.value=".25";camera();
    if(!canReplay(m)){move(l.n-1);return;}
    move(Math.max(0,m.seen-7));play();
  }
  function match(){
    if(!group)return;
    scene=seven.prepare(group,role.value,other.value,view.value);
    $("kind").textContent=other.value==="other"?"Two roles, identical hurdles and true readings.":"One frozen policy. Will the right height reading help over seven hurdles?";
    const a=group.sources[role.value],b=group.sources[role.value==="race"?"teach":"race"];
    $("weights").textContent="Blue · "+a+" / Orange · "+(other.value==="other"?b:a);
    columns();
    choice=null;peek=false;
    move(0);url();
  }
  async function load(){
    stop();scene=group=null;canvas.innerHTML="";
    $("jumps").replaceChildren();screen.inert=true;
    $("status").textContent="Opening the recording…";
    const n=++series,prefix=body.value+"-"+level.value+"-"+key.value;
    try{
      const rec=await data(prefix);
      if(n!==series)return;
      if(rec.task!==body.value||rec.level!==level.value||String(rec.key)!==key.value)throw Error("Incorrect course");
      group=rec;
      screen.inert=false;
      match();
      // Bound memory if a presenter browses all one hundred track layouts.
      const names=Object.keys(window.SEVEN).filter(k=>k!==prefix);
      while(names.length>4)delete window.SEVEN[names.shift()];
    }catch(err){
      if(n!==series)return;
      $("status").textContent="Cannot read this recording. Please keep the entire extracted folder together.";
      console.error(err);
    }
  }
  key.onchange=body.onchange=level.onchange=load;
  role.onchange=other.onchange=match;
  $("draw").onclick=()=>{
    const pos=pool.indexOf(+key.value);
    key.value=String(pool[(pos+1+Math.floor(Math.random()*(pool.length-1)))%pool.length]);
    load();
  };
  $("play").onclick=play;
  $("back").onclick=()=>{choice=null;move(0);};
  $("reveal").onclick=()=>{peek=!peek;reveal();};
  $("duel").onclick=()=>{
    choice=null;view.value="race";speed.value="1";camera();move(0);play();
  };
  speed.onchange=draw;
  view.onchange=()=>{choice=null;camera();draw();};
  seek.oninput=()=>{choice=null;move(+seek.value);};
  $("big").hidden=!screen.requestFullscreen;
  $("big").onclick=()=>{
    if(document.fullscreenElement)document.exitFullscreen?.();
    else screen.requestFullscreen?.().catch(()=>{});
  };
  document.addEventListener("keydown",ev=>{
    if(!scene||ev.ctrlKey||ev.metaKey||ev.altKey||["INPUT","SELECT"].includes(ev.target.tagName))return;
    if(/^Digit[1-7]$/.test(ev.code)&&!ev.repeat){ev.preventDefault();focus(ev.shiftKey?1:0,+ev.code.slice(-1)-1);}
    if(ev.code==="Space"&&!ev.repeat&&!["BUTTON","A"].includes(ev.target.tagName)){ev.preventDefault();play();}
    if(ev.code==="KeyF"&&!ev.repeat)$("big").onclick();
    if(ev.code==="ArrowRight"||ev.code==="ArrowLeft"){ev.preventDefault();move(frame+(ev.code==="ArrowRight"?1:-1));}
  });
  load();
})();
