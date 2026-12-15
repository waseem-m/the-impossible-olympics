"use strict";
(()=>{
  const $=id=>document.getElementById(id),video=$("sample"),status=$("status");
  const entries=window.PROGRAMME;
  if(!entries?.length){
    status.textContent="Missing local programme. Extract the full folder.";
    $("run").disabled=true;
    $("listen").disabled=true;
    return;
  }
  const feature=entries.find(f=>f.name==="photo-review")||entries[0];
  video.src=feature.mp4;video.poster=feature.art;
  let excerpt=false;
  $("full").hidden=!video.requestFullscreen;
  $("full").onclick=()=>video.requestFullscreen?.().catch(()=>{});
  const advise=msg=>{$("guide").textContent=msg;};
  video.onseeked=()=>{if(video.currentTime>5.6)excerpt=false;};
  video.ontimeupdate=()=>{
    if(excerpt&&video.currentTime>=5){
      video.pause();excerpt=false;
      advise("Look for a sharp picture and steady sound. Open the cinema when ready.");
    }
  };
  video.onerror=()=>advise("This browser could not open the film. Try the MP4 link and a local player.");
  $("listen").onclick=()=>{
    video.pause();excerpt=true;video.currentTime=0;
    video.play().catch(()=>advise("Use the video controls to press play, or try a local player."));
  };
  const titles=[
    ...entries,
    {short:"The height test · Full reel",mp4:"films/Height_Test.mp4"},
    {short:"Extra events · Full reel",mp4:"films/Extra_Events.mp4"}
  ];
  const items=titles.map(row=>{
    const a=document.createElement("a"),b=document.createElement("b");
    a.textContent=row.short;a.href=row.mp4;
    b.textContent="Waiting";a.append(b);$("results").append(a);
    return {row,a,b};
  });
  $("meter").max=titles.length;
  status.textContent=titles.length+" recordings in the programme, including the full reels.";
  const still=src=>new Promise(res=>{
    const im=new Image();
    const timer=setTimeout(()=>res(false),8000);
    const done=v=>{clearTimeout(timer);res(v);};
    im.onload=()=>done(im.naturalWidth>0&&im.naturalHeight>0);
    im.onerror=()=>done(false);
    im.src=src;
  });
  function verify(clip){
    return new Promise(res=>{
      const v=document.createElement("video");
      v.muted=true;v.preload="auto";v.playsInline=true;
      let settled=false;
      const timer=setTimeout(()=>finish("Seek timed out"),15000);
      const finish=result=>{
        if(settled)return;
        settled=true;clearTimeout(timer);
        v.onloadedmetadata=v.onseeked=v.onerror=null;
        v.removeAttribute("src");v.load();v.remove();
        res(result);
      };
      v.onerror=()=>finish("Cannot open");
      v.onloadedmetadata=()=>{
        const t=v.duration;
        if(v.videoWidth!==1920||v.videoHeight!==1080||!Number.isFinite(t)||t<=1||
           (clip.seconds&&Math.abs(t-clip.seconds)>.15)){
          finish("Check format");return;
        }
        const target=t-.36;
        v.onseeked=()=>{
          if(Math.abs(v.currentTime-target)>.3){finish("Check seek");return;}
          if(v.readyState>=2)finish("");
          else v.onloadeddata=()=>finish(v.readyState>=2?"":"No frame");
        };
        v.currentTime=target;
      };
      $("probe-host").append(v);
      v.src=clip.mp4;
      v.load();
    });
  }
  $("run").onclick=async()=>{
    const button=$("run");
    if(button.disabled)return;
    button.disabled=true;
    let ok=0,n=0;
    $("meter").value=0;
    for(const item of items){item.a.className="";item.b.textContent="Waiting";}
    try{
      for(const {row,a,b} of items){
        status.textContent="Checking "+(n+1)+" of "+items.length+" · "+row.short;
        b.textContent="Reading…";
        let error=await verify(row);
        if(!error&&row.art&&(!await still(row.art)||!await still(row.thumb)))error="Missing image";
        if(!error)ok++;
        a.className=error?"fail":"pass";
        b.textContent=error||"Ready";
        $("meter").value=++n;
      }
      status.textContent=ok===n?"All "+n+" files opened and seeked. Confirm sound with the five-second sample.":
        ok+" of "+n+" passed. Open the flagged files below to check your fallback.";
    }catch(_){status.textContent="The browser stopped after "+n+" checks. Try the individual film links.";}
    finally{button.disabled=false;button.textContent="Run again";}
  };
})();
