"use strict";
(()=>{
  const $=id=>document.getElementById(id),source=window.NOTICE;
  if(!source)return;
  const path=$("recordings").src.replace(/races\.js$/,"");
  const images=[0,1,2,3].map(j=>{const img=new Image();img.src=path+j+".jpg";return img;});
  const params=new URLSearchParams(location.search);
  const key=$("event"),delta=$("advance"),seek=$("seek"),svg=$("world"),speed=$("speed");
  key.value=Object.hasOwn(source,params.get("event"))?params.get("event"):"moon";
  delta.value=["-2","0","2"].includes(params.get("offset"))?params.get("offset"):"0";
  let scene,f=0,playback=null,prev,t0,end,zoom=false;
  const dec=notices.fmt2;
  function draw(){
    const k=Math.floor(f);
    const {world,t,to}=notices.at(scene,k),[a,b,c]=scene.lanes;
    svg.style.backgroundImage='url("'+images[world].src+'")';
    svg.innerHTML=notices.draw(scene,k,zoom);
    svg.setAttribute("aria-label","Three runs at "+dec(t)+" seconds. "+notices.names[world]);
    seek.value=String(k);
    seek.setAttribute("aria-valuetext",dec(t)+" seconds");
    $("play").textContent=playback!==null?"Pause":f>=1000?"Replay":"Play";
    let status;
    if(t<t0-2)status="<b>Identical so far.</b> All three lanes start on Earth with the same six motor commands.";
    else if(scene.lanes.every(l=>!l.finish&&t>=l.stop))status="<b>All three fell.</b> The clock keeps running. Every lane stays at its own final position.";
    else if(t<t0)status="<b>Still on Earth.</b> Blue has advance notice. Orange and purple are still identical.";
    else if(t>=end+2){
      const p=50*end;
      const after=l=>dec(l.x[p+100]-l.x[p])+" m";
      status="<b>First two seconds back on Earth.</b> Blue "+after(a)+" · Orange "+after(b)+" · Unchanged "+after(c)+".";
    }else if(t>=end)status="<b>Back on Earth.</b> Watch how much ground each lane covers in the next two seconds.";
    else if(to>=0)status="<b>Another two-second warning.</b> Blue receives notice of the upcoming switch to "+notices.codes[to]+".";
    else status="<b>"+notices.names[world]+".</b> Blue "+dec(a.x[k])+" m · Orange "+dec(b.x[k])+" m · Earth "+dec(c.x[k])+" m.";
    if(!a.finish&&a.stop<t0&&t>=a.stop)status="<b>Blue fell before the first change.</b> Recorded positions freeze at each fall. A switch cannot bring a runner back.";
    $("status").innerHTML=status;
  }
  function pause(){
    if(playback!==null)cancelAnimationFrame(playback);
    playback=null;prev=null;
  }
  function jump(v){
    pause();f=Math.max(0,Math.min(1000,Math.round(v)));draw();
  }
  function play(now){
    if(prev!=null)f+=(now-prev)*Number(speed.value)/20;
    prev=now;
    if(f>=1000){jump(1000);return;}
    if(Math.floor(f)!==Number(seek.value))draw();
    playback=requestAnimationFrame(play);
  }
  function toggle(){
    if(playback!==null){pause();draw();return;}
    if(f>=1000)f=0;
    playback=requestAnimationFrame(play);draw();
  }
  function changeLens(v){
    zoom=v;
    $("shared").setAttribute("aria-pressed",String(!zoom));
    $("individual").setAttribute("aria-pressed",String(zoom));
    $("lens").textContent=zoom?"Each torso is centred separately. Compare the real positions below the track.":"Watch the real gap open. Every lane shares one horizontal scale.";
    draw();
  }
  function update(){
    scene=notices.scene(source,key.value,Number(delta.value));
    t0=scene.plan[1][0];end=scene.plan.at(-1)[0];
    $("first").textContent=scene.first==null?"No pre-switch change above the reporting threshold. Check whether the runner reached the warning.":"The first change in a motor command exceeds one millionth of its full scale at "+dec(scene.first,3)+" s. Physics changes at "+t0+" s.";
    $("plan").textContent=scene.plan.slice(1).map(([t,w])=>notices.codes[w]+" at "+t+" s").join(" · ")+".";
    $("sources").textContent=scene.source+" · Start "+scene.key;
    jump(f);
    try{history.replaceState(null,"",location.pathname+"?"+new URLSearchParams({event:key.value,offset:delta.value}));}catch(e){/* No address update is required for offline playback. */}
  }
  function big(){
    if(!document.fullscreenEnabled)return;
    (document.fullscreenElement?document.exitFullscreen():$("cinema").requestFullscreen()).catch(()=>{});
  }
  $("play").onclick=toggle;
  $("shared").onclick=()=>changeLens(false);
  $("individual").onclick=()=>changeLens(true);
  const times={notice:()=>t0-2,before:()=>t0-.04,switch:()=>t0,restore:()=>end,after:()=>end+2,finish:()=>20};
  for(const [tag,when] of Object.entries(times))$(tag).onclick=()=>jump(50*when());
  seek.oninput=()=>jump(+seek.value);
  key.onchange=delta.onchange=update;
  $("big").onclick=big;
  $("big").hidden=!document.fullscreenEnabled;
  document.addEventListener("keydown",e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.target.matches("input,select,textarea")||e.target.matches("button")&&e.key===" ")return;
    if(e.key===" ")toggle();
    else if(e.key==="ArrowLeft")jump(Math.floor(f)-1);
    else if(e.key==="ArrowRight")jump(Math.floor(f)+1);
    else if(e.key.toLowerCase()==="c")changeLens(!zoom);
    else if(e.key.toLowerCase()==="f")big();
    else return;
    e.preventDefault();
  });
  document.addEventListener("visibilitychange",()=>{if(document.hidden){pause();draw();}});
  update();
})();
