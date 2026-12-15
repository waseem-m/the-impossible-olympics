"use strict";
(()=>{
  const $=id=>document.getElementById(id);
  const data=window.POOL;
  if(!data||data.ticks!==1001||data.hertz!==50)return;
  const selector=$("seed"),learn=$("learn"),seek=$("seek"),rate=$("speed"),court=$("pool");
  const keys=Array.from(new Set(data.swimmers.map(t=>t.seed)));
  let t=0,prior,animation=null,point="root",value="distance",race;
  const params=new URLSearchParams(location.search);
  for(const seed of keys)selector.append(new Option("Seed "+seed,String(seed)));
  selector.value=String(keys.includes(+params.get("seed"))?+params.get("seed"):keys[0]);
  if(params.get("point")==="body")point="body";
  if([".99","1"].includes(params.get("score")))value=params.get("score");
  $("measure").value=value;
  if(data.preview)learn.disabled=true;
  learn.value=!data.preview&&params.get("training")==="1"?"1":".99";
  const money=x=>basin.pretty(x);
  const compare=(a,b)=>{
    if(money(a)===money(b))return "Level to two decimal places.";
    return (a>b?"Orange":"Blue")+" leads by "+money(Math.abs(a-b))+(value==="distance"?" m.":".");
  };
  function draw(){
    const frame=Math.floor(t),j=Math.floor(frame/2);
    const step=j/25;
    seek.value=String(frame);
    const times=(frame/50).toFixed(2)+" s";
    seek.setAttribute("aria-valuetext",times);
    court.innerHTML=basin.draw(race,frame);
    court.setAttribute("aria-label","Replay at "+times+" for training pair "+race.seed);
    const [a,b]=race.curves.map(r=>r[j]);
    const shown=point==="body"?"Whole body":"Torso origin";
    $("status").innerHTML="<b>"+shown+" at "+money(step)+" s.</b> "+compare(a,b)+
      (j===0?" Press 1 s to see the opening stroke.":!animation&&j<=50?" Try the other point without advancing the clock.":"");
    $("play").textContent=animation!==null?"Pause":frame===1000?"Replay":"Play";
    if(j===500){
      const [x,y]=race.lanes.map(l=>l.values[500][0]);
      $("result").innerHTML="<b>Whole-body distance</b><br>Orange "+money(x)+" m &nbsp; / &nbsp; Blue "+money(y)+" m. This is one start. The chart can use another score.";
    }else{
      $("result").textContent="Try both measurements. The timed race always uses whole-body metres.";
    }
  }
  function stop(){
    if(animation!==null)cancelAnimationFrame(animation);
    animation=null;prior=null;
  }
  function jump(f){
    stop();
    t=Math.max(0,Math.min(1000,f));
    draw();
  }
  function animate(now){
    if(prior!=null)t+=(now-prior)*Number(rate.value)/20;
    prior=now;
    if(t>=1000){jump(1000);return;}
    if(Number(seek.value)!==Math.floor(t))draw();
    animation=requestAnimationFrame(animate);
  }
  function play(){
    if(animation!==null){stop();draw();return;}
    if(t>=1000)t=0;
    animation=requestAnimationFrame(animate);
    draw();
  }
  function pick(what){
    stop();
    point=what;
    value=$("measure").value;
    for(const k of ["root","body"])$(k).setAttribute("aria-pressed",String(point===k));
    race=basin.rescored(race,point,value);
    $("unit").textContent=value==="distance"?"Horizontal displacement from each point’s own start.":
      "Discounted sum of velocity minus effort, multiplied by 0.04 s. Scores update after each motor command.";
    draw();
    try{
      history.replaceState(null,"",location.pathname+"?"+new URLSearchParams({seed:race.seed,point,
        training:learn.value,score:value}));
    }catch(e){/* The address bar is optional offline. */}
  }
  function change(){
    race=basin.prepare(data,Number(selector.value),Number(learn.value));
    $("sources").textContent=race.lanes.map(l=>l.source).join("  /  ");
    pick(point);
  }
  async function screen(){
    try{
      if(document.fullscreenElement)await document.exitFullscreen();
      else if($("cinema").requestFullscreen)await $("cinema").requestFullscreen();
    }catch(e){console.warn("Full screen unavailable");}
  }
  $("big").onclick=screen;
  if(!$("cinema").requestFullscreen)$("big").hidden=true;
  $("body").onclick=()=>pick("body");
  $("root").onclick=()=>pick("root");
  $("one").onclick=()=>jump(50);
  $("finish").onclick=()=>jump(1000);
  $("play").onclick=court.onclick=play;
  $("measure").onchange=()=>pick(point);
  learn.onchange=selector.onchange=change;
  seek.oninput=()=>jump(+seek.value);
  rate.onchange=()=>{prior=null;};
  document.addEventListener("visibilitychange",()=>{if(document.hidden){stop();draw();}});
  document.addEventListener("keydown",e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.repeat||e.target.matches("input,select,textarea"))return;
    if(e.key===" "&&e.target.matches("button"))return;
    if(e.key===" ")play();
    else if(e.key==="ArrowLeft")jump(Math.floor(t)-1);
    else if(e.key==="ArrowRight")jump(Math.floor(t)+1);
    else if(e.key.toLowerCase()==="f")screen();
    else return;
    e.preventDefault();
  });
  change();
})();
