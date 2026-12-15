"use strict";
(()=>{
  const get=id=>document.getElementById(id);
  const input=get("height"), frames=get("time"), selector=get("start");
  const controls=[...document.querySelectorAll("[data-cm]")];
  let pinned=false,animation=0,session=null;
  let lens=false,physical=true,db,clip,frame=0,elapsed=0,running=false,last=0,limit=0;
  const chart=typeof heightCurve==="undefined"?()=>{}:heightCurve.mount(window.GRID,h=>{fresh=true;pick(h);});
  const motors=typeof firstCommand==="undefined"||!window.MEANS?null:firstCommand.mount(
    window.MEANS,h=>{fresh=true;pick(h);},()=>{
      fresh=false;
      seek(clip.lanes[0].cue);
      get("work-area").scrollIntoView({behavior:"instant",block:"start"});
    });
  const map=typeof placementMap==="undefined"||!window.PLACEMENTS?null:placementMap.mount(window.PLACEMENTS,(data,h,impact)=>{
    if(db!==data && db)pinned=false;
    db=data;
    if(h!=null)input.value=h;
    load();
    if(impact)get("impact").onclick();
  });
  const label=row=>row.jump?"Jump":row.hit?"Contact":row.clean?"Clean pass":"No pass";
  const classes=row=>row.jump?"ok":row.hit?"hit":"neutral";
  function show(){
    frames.value=frame;
    get("pin").setAttribute("aria-pressed",String(pinned));
    get("pin-text").textContent=pinned?"Hold "+(clip.lanes[0].start+frame*.01).toFixed(2)+" s":"Jump to each crossing";
    get("track").innerHTML=fieldView.draw(db,clip,frame,lens);
    get("lens").setAttribute("aria-pressed",String(lens));
    get("lens").textContent=lens?"Full body":"Foot camera";
    const done=frame>=limit;
    get("play").textContent=running?"Pause":done?"Replay":"Play";
  }
  function seek(k){
    animation++;
    running=false;
    frame=Math.max(0,Math.min(limit,k));
    elapsed=frame/100;
    show();
  }
  function pick(h,where="cross"){
    h=Math.max(10,Math.min(42,Math.round(Number(h))));
    clip=fieldView.compare(db,h,physical);
    const lane=clip.lanes[0],other=clip.lanes[1];
    input.value=h;
    get("reading").textContent=h+" cm";
    chart(db,h);
    if(map)map.show(db,h,physical);
    if(motors)motors(db,h);
    controls.forEach(button=>button.classList.toggle("active",Number(button.dataset.cm)===h));
    [...get("verdict").children].forEach((button,i)=>button.classList.toggle("chosen",i===h-10));
    const stop=Math.max(...clip.lanes.map(o=>Math.max(o.passed,o.land,o.cross,o.impact)));
    limit=Math.min(Math.max(...clip.lanes.map(o=>o.poses.length-1)),Math.max(155,stop+43));
    frames.max=limit;
    const at=lane.cross>=0?lane.cross:lane.impact>=0?lane.impact:limit;
    get("cross").textContent=lane.cross>=0?"At bar":lane.impact>=0?"Contact":"End";
    get("score").innerHTML=clip.lanes.map((r,i)=>{
      const title=i?(physical?"12 cm hurdle":"Always reads 12 cm"):(physical?h+" cm hurdle":"Reads "+h+" cm");
      const details=r.jump?r.peak.toFixed(1)+" cm peak gap · "+r.flight.toFixed(2)+" s in flight":r.hit?
          "Touched the physical hurdle.":r.clean?"Passed without a verified flight and landing.":"Did not pass the full obstacle.";
      return '<div class="lane-result"><div class="line"><span class="name">'+title+'</span><span>'+label(r)+'</span></div><p class="subline">'+details+'</p></div>';
    }).join("");
    let a=clip.response===null?"No measurable change in commands before contact.":"Motor commands differ before contact.";
    if(h===12)a="Both copies read 12 cm. Their recorded trajectories match exactly.";
    else if(physical){
      if(lane.jump&&other.jump){
        const gap=lane.peak-other.peak,seconds=lane.flight-other.flight;
        const signed=(v,n)=>(v>0?"+":"")+v.toFixed(n);
        a="Both jumps verified. Blue compared with orange &nbsp; <b>"+signed(gap,1)+" cm</b> peak gap &nbsp;·&nbsp; "+signed(seconds,2)+" s flight time.";
      }else if(lane.jump||other.jump)a="Only "+(lane.jump?"blue":"orange")+" completed a verified jump. Try the same bar with a false reading.";
      else a="Neither copy made a verified jump. Check for contact or a difficult landing.";
    }
    else if(lane.jump&&!other.jump)a+=" Only the accurate reading led to a verified jump.";
    else if(!lane.jump&&other.jump)a+=" Only the fixed reading led to a verified jump.";
    else if(lane.jump&&other.jump)a+=" Both clear the bar.";
    const origin=db.key===81001?"Standard start.":"Selected example.";
    const notice=origin+" Run-up "+db.bar+" m.";
    get("caption").innerHTML="<b>"+notice+"</b> "+a;
    get("source").textContent="Policy "+db.source+"  /  Start "+db.key+"  /  First hurdle at "+db.bar+" m  /  SHA-256 "+db.sha256;
    get("cross").onclick=()=>{fresh=false;seek(at);};
    const collision=Math.min(...clip.lanes.map(r=>r.impact>=0?r.impact:Infinity));
    get("impact").hidden=!(collision<=limit);
    get("impact").onclick=()=>{if(collision<=limit){fresh=false;lens=true;seek(collision);}};
    if(pinned&&session===db){
      fresh=false;
      seek(frame);
    }else{
      fresh=true;
      seek(where==="cross"?at:where);
    }
    session=db;
  }
  function load(){
    if(!map)db=window.TRACKS[selector.value];
    get("physical").setAttribute("aria-pressed",String(physical));
    get("sensor").setAttribute("aria-pressed",String(!physical));
    get("which").textContent=physical?"Blue hurdle":"Both hurdles";
    get("question").textContent=physical?"One policy, two real hurdles. How much higher does the blue runner jump?":"One real height in both lanes. Only the blue runner gets the correct reading.";
    get("legend").textContent="Each column is one centimetre. "+(physical?"The lower lane runs at 12 cm.":"The lower lane always reads 12 cm.");
    get("track").setAttribute("aria-label",get("question").textContent);
    const verdict=get("verdict");
    verdict.replaceChildren();
    for(const clip of db.clips){
      const c=fieldView.compare(db,clip.cm,physical);
      const button=document.createElement("button");
      button.title=c.cm+" cm · blue "+label(c.lanes[0])+" · orange "+label(c.lanes[1]);
      button.setAttribute("aria-label",button.title);
      button.innerHTML=c.lanes.map(row=>'<span class="'+classes(row)+'"></span>').join("");
      button.onclick=()=>pick(c.cm);
      verdict.append(button);
    }
    pick(input.value);
  }
  function loop(t,id){
    if(!running||id!==animation)return;
    elapsed+=Math.min(.15,Math.max(0,(t-last)/1000))*Number(get("rate").value);
    last=t;
    const next=Math.min(Math.round(elapsed*100),limit);
    if(next>=limit)running=false;
    if(next!==frame||!running){frame=next;show();}
    if(running)requestAnimationFrame(t=>loop(t,id));
  }
  let fresh=true;
  function toggle(){
    if(running){running=false;fresh=false;show();return;}
    if(frame>=limit||fresh){elapsed=0;frame=0;}
    fresh=false;running=true;last=performance.now();show();
    const id=++animation;
    requestAnimationFrame(t=>loop(t,id));
  }
  get("pin").onclick=()=>{pinned=!pinned;fresh=false;seek(frame);};
  get("again").onclick=()=>{fresh=false;seek(0);};
  get("play").onclick=toggle;
  get("lens").onclick=()=>{lens=!lens;show();};
  get("physical").onclick=()=>{physical=true;fresh=true;load();};
  get("sensor").onclick=()=>{physical=false;fresh=true;load();};
  frames.oninput=()=>{fresh=false;seek(Number(frames.value));};
  selector.onchange=()=>{
    fresh=true;
    if(map){animation++;running=false;map.choose();}
    else load();
  };
  if(get("runup"))get("runup").addEventListener("change",()=>{animation++;running=false;});
  input.oninput=()=>{fresh=true;pick(input.value);};
  controls.forEach(button=>button.onclick=()=>{fresh=true;pick(button.dataset.cm);});
  window.addEventListener("keydown",event=>{
    if(event.code==="Space"&&!event.repeat&&!["BUTTON","SELECT","SUMMARY","A"].includes(event.target.tagName)){
      if(!db||get("work-area")?.inert)return;
      event.preventDefault();toggle();
    }
  });
  document.querySelector('a[href="#guide"]').onclick=()=>{get("guide").open=true;};
  const initial=new URLSearchParams(location.search);
  if(initial.get("pin")==="1")pinned=true;
  if(initial.get("lens")==="feet")lens=true;
  if(initial.get("mode")==="sensor")physical=false;
  if(Object.hasOwn(window.TRACKS,initial.get("start")))selector.value=initial.get("start");
  if(initial.has("cm")&&Number.isFinite(Number(initial.get("cm"))))input.value=initial.get("cm");
  if(map)map.choose(Number(initial.get("x")),initial.get("at")==="impact");
  else{
    load();
    if(initial.get("at")==="impact")get("impact").onclick();
  }
})();
