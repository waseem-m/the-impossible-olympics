"use strict";
(()=>{
  const clips=window.PROGRAMME;
  const el=id=>document.getElementById(id);
  const video=el("film"),begin=el("begin"),next=el("next"),reveal=el("reveal");
  const cards=[],shortcuts=new Map();
  let index=-1,answer=false;
  const add=(tag,node,text)=>{
    const item=document.createElement(tag);
    node.append(item);
    if(text)item.textContent=text;
    return item;
  };
  function disclosure(value){
    answer=value;
    el("answer").hidden=!answer;
    el("result-label").parentElement.hidden=answer;
    reveal.textContent=answer?"Hide result":"Show result";
    reveal.setAttribute("aria-expanded",String(answer));
  }
  function choose(i,locate=true){
    index=(i+clips.length)%clips.length;
    const c=clips[index];
    video.pause();
    video.poster=c.art;
    video.src=c.mp4;
    video.load();
    begin.hidden=false;
    document.title=c.title+" | The Impossible Olympics";
    el("title").textContent=c.title;
    el("section").textContent="DEVELOPMENT   /   "+c.kind.toUpperCase();
    el("question").textContent=c.question;
    el("idea").textContent=c.prompt;
    el("result").textContent=c.evidence;
    el("index").textContent=String(index+1).padStart(2,"0")+"  /  "+clips.length;
    el("data").href=c.details;
    el("direct").href=c.mp4;
    cards.forEach((button,k)=>button.setAttribute("aria-pressed",String(k===index)));
    shortcuts.forEach((button,k)=>button.setAttribute("aria-pressed",String(k===index)));
    const list=el("list"),chosen=cards[index];
    const top=chosen.offsetTop-list.offsetTop;
    const bottom=top+chosen.offsetHeight;
    if(top<list.scrollTop||bottom>list.scrollTop+list.clientHeight)list.scrollTop=Math.max(0,top-38);
    disclosure(false);
    if(locate){
      try{history.replaceState(null,"","#"+c.name);}catch(e){location.hash=c.name;}
    }
  }
  function toggle(){
    if(video.paused){
      if(video.ended)video.currentTime=0;
      const playing=video.play();
      if(playing)playing.catch(()=>{begin.hidden=false;});
    }else video.pause();
  }
  function byHash(){
    const n=clips.findIndex(c=>c.name===location.hash.slice(1));
    if(n>=0&&n!==index)choose(n,false);
    if(index<0)choose(0,false);
  }
  let tab="";
  clips.forEach((c,i)=>{
    if(c.group!==tab){add("h2",el("list"),c.group);tab=c.group;}
    const btn=add("button",el("list"));
    const frame=add("img",btn);
    frame.alt="";
    frame.src=c.thumb;
    const copy=add("span",btn,c.short);
    add("small",copy,c.seconds+" s   ·   "+c.kind);
    btn.onclick=()=>{choose(i);if(innerWidth<921)video.scrollIntoView({block:"center"});};
    cards.push(btn);
  });
  const quick=[
    ["Swimming","race-pool"],
    ["Swim close-up","pool-lens"],
    ["Cat hurdles","race-cat","height-gauge-81001"],
    ["Biped hurdles","race-walk","height-shuffled-81001"],
    ["Biped physics","race-moon"],
  ];
  for(const [label,...ids] of quick){
    const target=ids.map(k=>clips.findIndex(c=>c.name===k)).find(i=>i>=0);
    if(target===undefined)continue;
    const button=add("button",el("sports"),label);
    button.onclick=()=>choose(target);
    shortcuts.set(target,button);
  }
  begin.onclick=toggle;
  video.onplay=()=>{begin.hidden=true;};
  video.onended=()=>{begin.hidden=false;};
  video.onerror=()=>{begin.hidden=true;el("question").textContent="Open the MP4 directly, or extract the entire folder before playback.";};
  reveal.onclick=()=>disclosure(!answer);
  next.onclick=()=>choose(index+1);
  window.addEventListener("hashchange",byHash);
  window.addEventListener("keydown",event=>{
    if(event.repeat||event.ctrlKey||event.metaKey||event.altKey||event.target===video)return;
    if(event.code==="Space"&&!["BUTTON","A","SUMMARY"].includes(event.target.tagName)){
      event.preventDefault();toggle();
    }
    if(event.code==="ArrowRight"||event.code==="ArrowLeft"){
      event.preventDefault();choose(index+(event.code==="ArrowRight"?1:-1));
    }
    if(event.code==="KeyF"&&video.requestFullscreen){
      event.preventDefault();
      if(document.fullscreenElement)document.exitFullscreen();
      else video.requestFullscreen().catch(()=>{});
    }
  });
  byHash();
})();
