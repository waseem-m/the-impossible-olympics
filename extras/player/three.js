/* 50 Hz replay at simultaneous physical ticks. Only the camera is smoothed. */
"use strict";
const threeLanes=(()=>{
  const engine=typeof module==="undefined"?fieldView:require("./joints.js");
  const {robot,biped,bar,fmt,box,txt,line,dot}=engine.art;
  const slate="#041b3d",gold="#ffcf40",mint="#61ffcd",orange="#ff8845",red="#ff8565";
  const hues=[orange,"#58e1ff","#ce9aff"];
  const specs={
    actual:{title:"THREE REAL HEIGHTS",order:["low","mid","high"],ask:"How many jumps will count?",
      details:"The athlete gets the true height in each lane. Look at the gap below the lowest part of the body."},
    tall:{title:"ONE TALL HURDLE",order:["under","fixedHigh","high"],ask:"How many will clear 40 cm?",
      details:"Every hurdle is 40 cm. Only the last lane gets the right reading. Can the other two still clear it?"},
    small:{title:"ONE LOW HURDLE",order:["low","fixedLow","over"],ask:"How many will clear 12 cm?",
      details:"Every hurdle is 12 cm. Only the first lane gets the right reading. A bigger leap can make landing harder."},
    marker:{title:"NO SOLID BAR",order:["mark12","mark26","mark40"],ask:"How many gaps reach 40 cm?",
      details:"There is no obstacle at the marker. Count lanes where the lowest point of the body rises at least 40 cm above the ground within a metre of the line."}
  };
  function unpack(v,cat){
    const raw=atob(v.pose), step=cat?33:29;
    if(raw.length!==v.n*2*step)throw Error("Truncated motion");
    const data=new DataView(Uint8Array.from(raw,c=>c.charCodeAt(0)).buffer);
    const states=Array.from({length:v.n},(_,i)=>{
      const c=Array.from({length:step},(_,j)=>data.getInt16(2*(i*step+j),true)*.001);
      const z=c.shift(),xs=c.filter((_,j)=>j%2===0),ys=c.filter((_,j)=>j%2===1);
      return {z,points:c,mid:(c[0]+c[2])/2,low:Math.min(...xs)-.31,high:Math.max(...xs)+.38,head:Math.max(...ys)+.39};
    });
    return {...v,states};
  }
  const pose=(r,i)=>r.states[Math.min(i,r.n-1)];
  function lock(rows,n,cat){
    // Keep the real bar AND the entire field in the same lens.
    const rise=Math.max(...rows.flatMap(r=>r.states.slice(0,n).map(p=>p.head)));
    const max=Math.min(cat?126:86,201/Math.max(1,rise));
    const span=Array.from({length:n},(_,i)=>{
      const a=Math.min(-.46,...rows.map(r=>pose(r,i).low));
      const b=Math.max(.46,...rows.map(r=>pose(r,i).high));
      return {a,b,s:Math.min(max,947/(b-a))};
    });
    // Zoom only when necessary and anticipate increasing separation.
    let s=span[n-1].s;
    for(let i=n-1;i>=0;i--){
      s=span[i].s=Math.min(span[i].s,s+1.3);
    }
    let center=-1.22;
    for(const e of span){
      s=e.s=Math.min(e.s,s+1.3);
      const goal=Math.max(-1.22,(e.a+e.b)*.48-.10);
      center=Math.max(e.b-474/s,Math.min(e.a+474/s,center+(goal-center)*.085));
      e.cx=750-center*s;
    }
    return span;
  }
  function prepare(all,runner,mode){
    const spec=specs[mode],raw=all[runner],cat=runner.startsWith("cat-"),marker=mode==="marker";
    const lanes=spec.order.map((key,j)=>unpack(raw.clips[key],cat));
    for(const [i,v] of lanes.entries()){
      if(v.read!==[12,26,40][i]||v.time!==lanes[0].time||v.cue!==lanes[0].cue)throw Error("Inconsistent cue");
      if(v.height!==(marker?0:mode==="small"?12:mode==="tall"?40:v.read))throw Error("Bar mismatch");
    }
    const n=Math.max(...lanes.map(l=>l.n));
    const count=lanes.filter(l=>marker?l.peak>=40:l.jump===1).length;
    const camera=lock(lanes,n,cat);
    const event=Math.max(0,...lanes.map(l=>l.touch>=0?l.touch:l.cross));
    const cue=lanes[0].cue;
    const focus=lanes.map(l=>l.touch>=0?l.touch:l.top).filter(i=>i>=0&&i<n);
    return {key:runner,bar:raw.bar,n,marker,mode,cat,count,camera,lanes,source:raw.source,
            cue,closest:Math.min(n-1,focus.length?Math.min(...focus):event),prompt:spec.ask};
  }
  function change(raw,a,limit){
    const cat=raw.task==="cat", c=raw.clips;
    const lanes=[c["12_-1"],c[a+"_"+limit],c["40_-1"]].map(v=>unpack(v,cat));
    if(lanes.some(l=>l.height!==40||l.time!==lanes[0].time||l.cue!==lanes[0].cue))
      throw Error("The three approaches should share a start and a solid bar");
    const l=lanes[1],n=Math.max(...lanes.map(r=>r.n)),camera=lock(lanes,n,cat);
    const baseline=lanes[a===12?0:2];
    const diff=l.jump-baseline.jump;
    const near=lanes.map(r=>r.touch>=0?r.touch:r.cross).filter(i=>i>=0&&i<n);
    return {key:raw.task+"-teach",bar:raw.bar,n,camera,cat,lanes,source:raw.source,
            cue:l.cue,limit,delta:diff,marker:false,mode:"late",closest:near.length?Math.min(...near):n-1};
  }
  function outcome(l,marker){
    if(marker)return l.cross<0&&l.top<0?"No reading":l.peak.toFixed(1)+" cm";
    if(l.hit===1)return "Contact";
    if(l.jump===1)return "Jump";
    if(l.clear===1)return "Pass only";
    return "No jump";
  }
  function draw(scene,i,key,finished=false,rate=.25){
    const {lanes,camera,marker,cat}=scene;
    const {s,cx}=camera[i],t=lanes[0].time+i/50;
    const people=cat?"CAT":"BIPED";
    const tag=scene.key.endsWith("teach")?"HEIGHT":"RACE";
    const late=scene.mode==="late",update=lanes[1].switchAt;
    const phase=late&&(update>=0&&i>=update);
    const status=scene.cue<0?"NO READING":i<scene.cue?"BEFORE THE READING":finished?"FINAL RULINGS":"READINGS ON";
    const cap=late?(scene.limit<0?"CONSTANT READING":
        ((scene.limit/100).toFixed(1)+" m   /   "+(finished?"FINAL RULINGS":phase?"READING CHANGED":i<scene.cue?"APPROACH":"FIRST READING"))):status;
    let out=box(-44,15,498,87,slate)+txt(24,49,21,"THE IMPOSSIBLE OLYMPICS","white","start",true)+txt(23,88,36,late?"THE LATE CALL":"CALL THE JUMP",gold,"start",true);
    out+=box(489,22,520,70,slate)+txt(750,54,24,late?"ONE SOLID 40 CM HURDLE":specs[scene.mode].title,"white","middle",true);
    out+=txt(750,81,18,people+(late?"":"   /   "+tag)+"   /   "+cap,gold,"middle");
    out+=box(1045,15,523,87,slate)+txt(1090,54,26,t.toFixed(2)+" s","white","start",true)+txt(1465,54,23,"START "+key,"white","end",true);
    out+=txt(1090,87,18,rate.toFixed(2)+"× SPEED","#9bdbff")+txt(1465,87,18,"FIRST BAR AT "+scene.bar+" m",gold,"end");
    for(let j=0;j<3;j++){
      const l=lanes[j],base=374+230*j,c=hues[j],a=pose(l,i),p=a.points;
      const x=cx+a.mid*s;
      const points=[];
      for(let k=0;k<p.length;k+=4)points.push([[cx+p[k]*s,base-p[k+1]*s],[cx+p[k+2]*s,base-p[k+3]*s]]);
      const flag=l.touch>=0&&i>=l.touch?"hit":l.passed>=0&&i>=l.passed?"passed":"";
      const under=Math.max(.0,a.z);
      out+='<ellipse cx="'+fmt(x)+'" cy="'+fmt(base+1)+'" rx="'+fmt((cat?.7:.48)*s/(1+under))+'" ry="5.4" fill="#251225" opacity=".61"/>';
      for(let k=Math.max(0,i-26);k<i&&k<l.n;k+=3){
        const q=pose(l,k);
        if(Math.abs(q.mid)>1.5)continue;
        const point=[cx+q.mid*s,base-(q.points[1]+q.points[3])*s*.5];
        out+=dot(point,3.6,slate)+dot(point,2.1,"white");
      }
      if(marker){
        out+=line([cx,base],[cx,base-s*1.25],3,slate,'stroke-dasharray="8 8"');
        out+=line([cx-s,base-s*.4],[cx+s,base-s*.4],3,gold,'stroke-dasharray="7 7"');
      }
      const active=late&&j===1;
      if(active&&scene.limit>=0){
        const xg=cx-s*scene.limit/100,flash=phase&&i<update+20;
        const color=phase?gold:"#daedff";
        if(xg>242&&xg<1253){
          out+=line([xg,base+6],[xg,base-177],flash?6:3,color,'stroke-dasharray="8 8"');
          out+=dot([xg,base-177],7,slate)+dot([xg,base-177],4,color);
          if(flash)out+=box(xg-89,base-214,185,32,slate)+txt(xg,base-191,18,"NEW READING",gold,"middle",true);
        }
      }
      out+=cat?robot(points,c,s):biped(points,c,s);
      if(!marker)out+=bar(cx,base,l.height,s,flag);
      const cue=l.cue>=0&&i>=l.cue;
      out+=box(-41,base-155,273,129,slate)+box(189,base-155,37,129,c);
      const report=active&&phase?l.after:l.read;
      const role=active&&scene.limit>=0?"SWITCH":late?"CONSTANT":"READING";
      out+=txt(24,base-121,19,role,c)+txt(23,base-78,35,cue?report+" cm":"Waiting",active&&phase?gold:"white","start",true);
      out+=txt(24,base-46,18,active&&scene.limit>=0?l.read+" → "+l.after+" CM":marker?"NO BAR":"BAR   "+l.height+" CM","#b3d8ef");
      let label="Floor gap",body=(100*under).toFixed(1)+" cm",tint="white";
      if(finished){
        label=marker?"Peak gap":outcome(l,false);
        body=marker?outcome(l,true):l.jump===1?l.flight.toFixed(2)+" s flight":l.hit?"Solid bar":"No credit";
        tint=(marker?l.peak>=40:l.jump)?mint:red;
      }else if(flag==="hit"){
        label="Contact";body="Bar hit";tint=red;
      }else if(i>=l.n-1&&l.fall){
        label="Fall";body="Stopped";tint=red;
      }else if(l.ok>=0&&i>=l.ok&&l.jump===1){
        label="Jump";body=l.flight.toFixed(2)+" s flight";tint=mint;
      }else if(!marker&&flag==="passed"){
        label="Passed";tint=gold;
      }else if(marker&&l.top>=0&&i>=l.top){
        label="Peak gap";body=l.peak.toFixed(1)+" cm";tint=l.peak>=40?mint:gold;
      }
      out+=box(1261,base-142,301,106,slate)+txt(1476,base-101,25,label,tint,"end",true)+txt(1476,base-62,26,body,"white","end");
    }
    return out;
  }
  // Photos use the original maximum-gap substep, never a nearby video
  // frame. A common scale fits all three poses and their physical bars.
  function peaks(scene,key){
    const {cat,lanes,marker}=scene;
    const items=lanes.map(l=>l.photo);
    const left=[-.32],right=[.32],high=[1.4];
    for(const o of items)if(o){
      const x=o.points.filter((v,j)=>j%2===0),y=o.points.filter((v,j)=>j%2===1);
      left.push(Math.min(...x)-.36);right.push(Math.max(...x)+.37);
      high.push(Math.max(...y)+.38);
    }
    const a=Math.min(...left),b=Math.max(...right),s=Math.min(403/(b-a),337/Math.max(...high));
    const g=588;
    const rect=(x,y,w,h,c,alpha=1)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" opacity="'+alpha+'"/>';
    let out=rect(0,170,1500,694,"#081e42",.49);
    out+=box(-50,14,578,91,slate)+txt(24,50,21,"THE IMPOSSIBLE OLYMPICS","white","start",true)+txt(24,89,36,"PEAK POSES",gold,"start",true);
    out+=box(536,23,459,72,slate)+txt(759,54,24,specs[scene.mode].title,"white","middle",true)+txt(760,81,18,"EACH AT ITS OWN TIME",gold,"middle");
    out+=box(1008,14,582,91,slate)+txt(1057,53,25,(cat?"CAT":"BIPED")+"   /   START "+key,"white","start",true);
    out+=dot([1068,80],8,gold)+txt(1086,87,18,"Centre of mass")+dot([1295,80],8,mint)+txt(1313,87,18,"Lowest point");
    out+=rect(0,600,1500,264,"#061d3f");
    for(let j=0;j<3;j++){
      const x=500*j,c=hues[j],l=lanes[j],o=items[j];
      const origin=x+225-s*(a+b)/2;
      const screen=(x,y)=>[origin+x*s,g-y*s];
      if(j)out+=rect(x-2,180,4,580,"#6284ac",.84);
      out+=box(x+17,157,466,69,slate)+txt(x+52,184,21,"READING   "+l.read+" CM",c,"start",true);
      out+=txt(x+52,211,19,marker?"Flat track":"Real bar   "+l.height+" cm");
      if(!o){
        out+=box(x+38,375,424,57,slate)+txt(x+250,410,23,"Window never reached","white","middle");
        out+=txt(x+250,683,25,"No peak to measure","#afcae6","middle");
        continue;
      }
      out+=txt(x+445,204,31,o.time.toFixed(cat?2:3)+" s","white","end",true);
      out+=line([x+19,g],[x+479,g],4,"white");
      out+=line([origin,g-1],[origin,g-Math.min(337,s*1.45)],3,"white",'stroke-dasharray="8 8" opacity=".63"');
      const p=[];
      for(let k=0;k<o.points.length;k+=4)p.push([screen(...o.points.slice(k,k+2)),screen(...o.points.slice(k+2,k+4))]);
      if(!marker){
        const height=s*l.height/100;
        out+=rect(fmt(origin-s*.055),fmt(g-height),fmt(s*.11),fmt(height),gold,.86)+line([origin-s*.055,g-height],[origin+s*.055,g-height],2,"white");
      }
      out+=cat?robot(p,c,s):biped(p,c,s);
      const z=screen(...o.centre),v=screen(o.lowest,o.floor);
      const slider=x+461;
      for(const [u,k] of [[z,gold],[v,mint]]){
        out+=line(u,[slider,u[1]],2,k,'stroke-dasharray="6 6"')+dot(u,11,slate)+dot(u,7,k);
        out+=line([slider-8,u[1]],[slider+8,u[1]],3.4,k);
      }
      out+=line([slider,z[1]],[slider,v[1]],4,gold);
      if(v[1]<g)out+=line([slider,v[1]],[slider,g],4,mint);
      out+=txt(x+36,649,32,"Peak gap",mint,"start",true)+txt(x+460,649,40,l.peak.toFixed(1)+" cm",mint,"end",true);
      out+=txt(x+36,700,25,"Centre height",gold)+txt(x+460,700,28,(100*o.centre[1]).toFixed(1)+" cm",gold,"end");
      out+=txt(x+36,742,25,"Reach below centre")+txt(x+460,742,28,(100*(o.centre[1]-o.floor)).toFixed(1)+" cm","white","end");
    }
    out+=line([38,765],[1460,765],1.8,"#50759e");
    out+=txt(750,805,26,"More room below the feet can come from a higher centre, a shorter reach, or both.","white","middle",true);
    out+=txt(750,841,21,"Each peak is within a metre of the line. Floor gaps start at zero. These snapshots do not decide a jump.","#b1cae4","middle");
    return out;
  }
  function peakText(scene){
    const [l,,h]=scene.lanes,a=l.photo,b=h.photo;
    if(!a||!b)return "At least one runner did not enter the window. No paired height comparison is possible.";
    const g=h.peak-l.peak,z=100*(b.centre[1]-a.centre[1]),r=100*(a.centre[1]-a.floor-b.centre[1]+b.floor);
    const sign=x=>(Math.abs(x)<.05?"0.0":(x>0?"+":"−")+Math.abs(x).toFixed(1))+" cm";
    const tail=a.floor<0||b.floor<0?" Floor overlap adds a correction.":"";
    return "<b>40 vs 12 cm reading</b> &nbsp; Gap "+sign(g)+" &nbsp; / &nbsp; Centre "+sign(z)+" &nbsp; / &nbsp; Shorter reach "+sign(r)+
      ".<br>"+(scene.marker?"Same flat track. Only the reading changes.":"A collision can change the peak. Choose No hurdle to isolate the reading.")+tail;
  }
  return {specs,prepare,change,draw,outcome,peaks,peakText};
})();
if(typeof module!=="undefined")module.exports=threeLanes;

