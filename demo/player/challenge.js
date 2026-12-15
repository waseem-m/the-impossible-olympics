"use strict";
(()=>{
  const $=id=>document.getElementById(id), all=q=>Array.from(document.querySelectorAll(q));
  const index=window.MATCHES;
  if(!index?.keys?.length||index.fps!==50){
    $("verdict").textContent="Missing recordings. Open this page from the complete local exhibition folder.";
    return;
  }
  const votes=all("[data-vote]"), tests=all("[data-mode]");
  const params=new URLSearchParams(location.search), choices=index.keys;
  let runner=params.get("athlete"), mode=params.get("test");
  if(!Object.keys(index.counts).includes(runner)) runner="cat-teach";
  if(!Object.keys(threeLanes.specs).includes(mode))mode="actual";
  const heat=$("heat"), athlete=$("athlete"), seek=$("seek"), race=$("race");
  for(const k of choices)heat.append(new Option(String(k),String(k)));
  heat.value=String(choices.includes(Number(params.get("start")))?Number(params.get("start")):choices[0]);
  athlete.value=runner;
  const outstanding=new Map();
  const dataHome=document.querySelector('script[src$="challenge/index.js"]').src.replace(/index\.js$/,"");
  function heatData(k){
    if(window.HEATS?.[k])return Promise.resolve(window.HEATS[k]);
    if(!outstanding.has(k)){
      const promise=new Promise((resolve,reject)=>{
        const tag=document.createElement("script");
        tag.src=dataHome+"start-"+k+".js";
        tag.onload=()=>{tag.remove(); window.HEATS?.[k]?resolve(window.HEATS[k]):reject(Error("Missing heat"));};
        tag.onerror=()=>{tag.remove(); reject(Error("No record for "+k));};
        document.body.append(tag);
      });
      outstanding.set(k,promise);
      promise.then(()=>outstanding.delete(k),()=>outstanding.delete(k));
    }
    return outstanding.get(k);
  }
  let photos=false,scene=null,key=0,revision=0,pick=null,head=0,playing=false,revealed=false,opened=false,previous=0,frame=null;
  const speed=()=>Number($("speed").value);
  function controls(){
    $("play").textContent=playing?"Pause":revealed&&head===scene.n-1?"Replay":"Play";
    $("show").textContent=playing?"Pause":head===scene.n-1?"Replay the jump":head>0?"Continue":"Watch the jump";
    $("cue").disabled=scene.cue<0;
    $("peaks").disabled=!scene.lanes.every(l=>l.photo!==undefined);
    $("peaks").setAttribute("aria-pressed",String(photos));
    $("peaks").textContent=photos?"Show race":"Peak poses";
    for(const vote of votes){
      const i=Number(vote.dataset.vote);
      vote.setAttribute("aria-pressed",String(pick===i));
      vote.disabled=opened;
      vote.classList.toggle("right",revealed&&i===scene.count);
    }
  }
  function results(){
    if(!revealed)return;
    const order=threeLanes.specs[mode].order;
    const answer=scene.marker?" reach 40 cm under the body":" earn a verified jump";
    const report=scene.lanes.map(l=>l.read+" cm → "+threeLanes.outcome(l,scene.marker)).join(" &nbsp; / &nbsp; ");
    const clue=pick===null?"":pick===scene.count?"<strong>Correct.</strong> ":"Your call was "+pick+". ";
    const collective=scene.marker?" at or above 40 cm":" verified";
    $("verdict").innerHTML=clue+"<b>"+scene.count+" of 3"+collective+".</b> &nbsp; "+report+
      "<br>Final rulings use the complete run. Replay a different test on the same start to check what changed.";
    const count=index.counts[runner];
    $("sums").textContent=scene.marker?
      "These are peak gaps within one metre of the marker. A collision cannot cause the jump. There is no jump credit on this track.":
      "Out of "+choices.length+" starts, with readings of 12, 26 and 40 cm, respectively, "+
      order.map(k=>count[k]).join(", ").replace(/, (\d+)$/, " and $1")+answer+".";
  }
  function paint(){
    if(photos){
      race.innerHTML=threeLanes.peaks(scene,key);
      race.setAttribute("aria-label","Peak poses at separate instants on start "+key);
      $("verdict").innerHTML=threeLanes.peakText(scene);
      return;
    }
    const i=Math.floor(head);
    seek.value=String(i);
    seek.setAttribute("aria-valuetext",(scene.lanes[0].time+i/index.fps).toFixed(2)+" seconds");
    race.innerHTML=threeLanes.draw(scene,i,key,i===scene.n-1,speed());
    race.setAttribute("aria-label",threeLanes.specs[mode].title+", start "+key+", "+seek.getAttribute("aria-valuetext"));
  }
  function stop(){
    if(frame!==null)cancelAnimationFrame(frame);
    frame=null;playing=false;previous=0;
  }
  function go(t){
    if(!playing||!scene)return;
    if(previous)head+=Math.max(0,t-previous)*speed()*.001*index.fps;
    previous=t;
    if(head>=scene.n-1){
      head=scene.n-1;
      stop();revealed=true;controls();results();paint();return;
    }
    if(Number(seek.value)!==Math.floor(head))paint();
    frame=requestAnimationFrame(go);
  }
  function commit(){
    if(opened)return;
    opened=true;
    $("verdict").textContent=(pick===null?"No prediction recorded.":"Prediction locked at "+pick+".")+
      " Watch the feet. A clean pass still needs a stable landing.";
    if(scene.marker)$("verdict").textContent=(pick===null?"Watch the peak gaps.":"Prediction locked at "+pick+".")+
      " Count gaps of 40 cm or more, regardless of a later fall.";
  }
  function togglePeaks(){
    if(!scene||$("peaks").disabled)return;
    stop();commit();photos=!photos;
    if(!photos)restore();
    controls();paint();
  }
  function restore(){
    photos=false;
    if(revealed)results();
    else $("verdict").textContent="The three replays share the same clock. Watch the landing to check the result.";
  }
  function play(){
    if(!scene)return;
    if(photos)restore();
    if(playing){stop();controls();return;}
    commit();
    if(head>=scene.n-1)head=0;
    previous=0;playing=true;controls();paint();frame=requestAnimationFrame(go);
  }
  function jump(n){
    if(!scene)return;
    stop();
    if(photos)restore();
    head=Math.max(0,Math.min(scene.n-1,n));
    if(head>0)commit();
    if(head>=scene.n-1){revealed=true;results();}
    controls();paint();
  }
  function choose(i){
    if(!scene||opened)return;
    pick=pick===i?null:i;
    $("verdict").textContent=pick===null?"No prediction selected.":"Your call is "+pick+
      " of 3. Play to find out.";
    controls();
  }
  async function reset(){
    const version=++revision;
    stop();
    scene=null;head=0;photos=false;opened=false;revealed=false;pick=null;
    seek.value=0;
    key=Number(heat.value);runner=athlete.value;
    if(!choices.includes(key))return;
    const spec=threeLanes.specs[mode];
    tests.forEach(el=>el.setAttribute("aria-pressed",String(el.dataset.mode===mode)));
    votes.forEach(v=>{v.disabled=true;v.classList.remove("right");v.setAttribute("aria-pressed","false");});
    $("question").textContent=spec.ask;
    $("prompt").textContent=spec.details;
    $("verdict").textContent="Opening start "+key+"…";
    $("sums").textContent="Watch this attempt to see the record across starts.";
    $("weights").textContent="";
    $("rule").textContent=mode==="marker"?
      "The marker has no collision physics. The dashed segment is 40 cm above the ground. Measure peak clearance when the torso is within one metre.":
      "A verified jump needs flight through the crossing, a clean pass by the whole body and a steady foot landing. A contact or a step over earns no credit.";
    $("origin").textContent=(index.practice?"Practice preview. ":"Extension comparison. ")+
      "One frozen policy in every lane. All three start in the same state and run without interacting.";
    $("peaks").disabled=$("play").disabled=$("show").disabled=seek.disabled=$("cue").disabled=$("focus").disabled=true;
    race.innerHTML="";
    try{
      const data=await heatData(key);
      if(version!==revision)return;
      scene=threeLanes.prepare(data,runner,mode);
      seek.max=String(scene.n-1);
      $("peaks").disabled=$("play").disabled=$("show").disabled=seek.disabled=$("focus").disabled=false;
      $("weights").textContent=scene.source;
      $("verdict").textContent="One athlete, three copies. Pick a number before watching or play without a prediction.";
      controls();paint();
      try{
        history.replaceState(null,"",location.pathname+"?"+new URLSearchParams({athlete:runner,start:key,test:mode}));
      }catch(e){/* local files may not allow URL edits */}
    }catch(e){
      if(version===revision)$("verdict").textContent="Could not load this start. Check that the recording files were copied with this page.";
      console.error(e);
    }
  }
  heat.onchange=athlete.onchange=reset;
  tests.forEach(e=>e.onclick=()=>{mode=e.dataset.mode;reset();});
  votes.forEach(e=>e.onclick=()=>choose(Number(e.dataset.vote)));
  $("random").onclick=()=>{
    const pool=choices.length>1?choices.filter(k=>k!==key):choices;
    heat.value=String(pool[Math.floor(Math.random()*pool.length)]);
    reset();
  };
  $("speed").onchange=()=>{previous=0;if(scene)paint();};
  seek.oninput=()=>jump(Number(seek.value));
  $("play").onclick=$("show").onclick=play;
  $("cue").onclick=()=>{if(scene)jump(scene.cue);};
  $("focus").onclick=()=>{if(scene)jump(scene.closest);};
  $("peaks").onclick=togglePeaks;
  race.onclick=play;
  async function screen(){
    try{
      if(document.fullscreenElement)await document.exitFullscreen();
      else if($("cinema").requestFullscreen)await $("cinema").requestFullscreen();
    }catch(e){console.warn("Full screen is unavailable");}
  }
  $("big").onclick=screen;
  if(!$("cinema").requestFullscreen)$("big").hidden=true;
  document.addEventListener("visibilitychange",()=>{if(document.hidden&&scene){stop();controls();}});
  document.addEventListener("keydown",e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.repeat||!scene||e.target.matches("input,select,textarea"))return;
    if(e.key===" "&&e.target.matches("button"))return;
    if(/^[0-3]$/.test(e.key))choose(Number(e.key));
    else if(e.key===" ")play();
    else if(e.key==="ArrowLeft")jump(Math.floor(head)-1);
    else if(e.key==="ArrowRight")jump(Math.floor(head)+1);
    else if(e.key.toLowerCase()==="f")screen();
    else if(e.key.toLowerCase()==="p")togglePeaks();
    else return;
    e.preventDefault();
  });
  reset();
})();
