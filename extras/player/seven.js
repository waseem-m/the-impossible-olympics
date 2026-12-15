/* Each replay is actor output at recorded physics ticks. Cameras never advance the runner. */
"use strict";
const seven=(()=>{
  const renderer=typeof module!=="undefined"?require("./joints.js"):fieldView;
  const {fmt,robot,biped,line,txt,dot,box,poly}=renderer.art;
  const navy="#041938",dark="#06152f",gold="#ffca38",white="#ffffff",mint="#69ffca",red="#ff8165";
  const colors=["#52e4ff","#ff9055"],W=1600,H=900;
  const clamp=(a,x,b)=>Math.max(a,Math.min(x,b));
  const rect=(x,y,w,h,c,other="")=>'<rect x="'+fmt(x)+'" y="'+fmt(y)+'" width="'+fmt(w)+'" height="'+fmt(h)+'" fill="'+c+'" '+other+'/>';
  const link=(file,x,y,w,h)=>'<use xlink:href="#'+file+'" transform="translate('+fmt(x)+' '+fmt(y)+') scale('+fmt(w/1600)+' '+fmt(h/900)+')"/>';
  function definitions(url){
    let out='<defs>';
    for(const key of ["crowd","rail","surface"]){
      out+='<image id="tex-'+key+'" width="1600" height="900" xlink:href="'+url(key)+'" preserveAspectRatio="none"/>';
    }
    return out+'</defs>';
  }
  function decode(row,cat){
    const binary=atob(row.motion),step=cat?35:31;
    if(binary.length!==row.n*2*step||row.n<2||row.n>1001)throw Error("Truncated recording");
    const raw=new DataView(Uint8Array.from(binary,a=>a.charCodeAt(0)).buffer);
    const poses=Array.from({length:row.n},(_,i)=>{
      const offset=2*step*i,x=.001*raw.getInt32(offset,true),floor=.001*raw.getInt16(offset+4,true);
      const p=Array.from({length:step-3},(_,j)=>raw.getInt16(offset+6+2*j,true)*.001+(j%2?0:x));
      const top=Math.max(...p.filter((v,k)=>k%2===1))+(cat?.36:.33);
      return {x,floor,p,top};
    });
    if(Math.abs(poses[row.n-1].x-row.metres)>.000501)throw Error("Displaced endpoint");
    return {...row,poses};
  }
  const pose=(r,i)=>r.poses[Math.min(r.n-1,i)];
  function smooth(data,n){
    const out=[];
    const sum=[0];
    for(const v of data)sum.push(sum.at(-1)+v);
    for(let i=0;i<data.length;i++){
      const a=Math.max(0,i-n),b=Math.min(sum.length-1,i+n+1);
      out.push((sum[b]-sum[a])/(b-a));
    }
    return out;
  }
  function follow(lanes,cat,lens){
    const f=Array.from({length:1001},(_,i)=>i);
    const points=f.map(k=>lanes.map(l=>pose(l,k).x));
    if(lens!=="race"){
      const j=lens==="blue"||lens==="solo0"?0:1;
      const xs=smooth(smooth(points.map(r=>r[j]),5),4);
      const top=Math.max(...lanes.map(r=>Math.max(...r.poses.map(p=>p.top))));
      const s=Math.min(cat?141:96,214/top)*(lens.startsWith("solo")?2.03:1);
      return f.map(i=>({s,left:xs[i]-.37*W/s,span:W/s}));
    }
    // Initial line at 17.5%. Follow around 25 m, without matching stride vibrations.
    const head=points.map(row=>Math.max(...row)),last=points.map(row=>Math.min(...row));
    const gap=f.map(i=>Math.max(0,head[i]-last[i]-25));
    const widen=smooth(smooth(gap,11),14);
    const goal=head.map(t=>t<23?0:t>27?t-25:(t-23)**2/8);
    const centre=smooth(smooth(goal,8),8);
    return f.map(i=>{
      const span=40+1.16*widen[i];
      const left=clamp(head[i]-(span-2.2),-7+centre[i]-.94*(span-40),last[i]-2.2);
      return {s:W/span,left,span};
    });
  }
  function prepare(data,role,other,lens){
    const cat=data.task==="cat",opposite=role==="race"?"teach":"race";
    const labels=[role,other==="other"?opposite:role+other];
    const lanes=labels.map(name=>decode(data.clips[name],cat));
    for(let k=0;k<7;k++){
      const [a,b]=lanes.map(l=>l.marks[k]);
      if(a.x!==b.x||a.cm!==b.cm)throw Error("Different courses in one race");
    }
    return {data,role,labels,lanes,lens,cat,camera:follow(lanes,cat,lens)};
  }
  const known=(time,frame)=>time>=0&&frame>=time;
  function decision(bar,frame=1000){
    if(known(bar.touch,frame))return "Hit";
    if(known(bar.credit,frame)&&bar.jump)return "Jump";
    if(frame===1000)return bar.clean?"Pass only":bar.cross>=0?"No pass":"Unreached";
    if(known(bar.passed,frame))return "Passed";
    if(known(bar.seen,frame))return "Approach";
    return "";
  }
  function score(row,frame){
    return row.marks.reduce((n,b)=>n+Number(b.jump===1&&known(b.credit,frame)),0);
  }
  function bg(c,solo){
    let out="";
    const mid=c.left+c.span*.5;
    out+=link("tex-crowd",clamp(-363,-36-mid*2.1,-1),-25,1964,324);
    function tile(key,w,y,h,start){
      const left=-((start%w+w)%w);
      for(let x=left;x<W;x+=w)out+=link(key,x,y,w+1,h);
    }
    tile("tex-rail",3370,298,45,mid*11);
    tile("tex-surface",38*c.s,342,523,c.left*c.s);
    for(const y of (solo?[353,855]:[353,605,855]))out+=line([0,y],[W,y],4,white);
    const zero=-c.left*c.s;
    if(zero>=-9&&zero<=W+9){
      out+=line([zero,355],[zero,854],5,white);
      out+=box(zero-64,298,129,42,navy)+txt(zero,328,24,"START",gold,"middle",true);
    }
    for(let m=Math.floor(c.left);m<=c.left+c.span+1;m++){
      const x=c.s*(m-c.left);
      for(const y of (solo?[355,855]:[355,607,855])){
        const sign=y>800?-1:1;
        out+=line([x,y],[x,y+sign*(m%5===0?21:9)],m%5===0?3:2,white,'opacity=".65"');
      }
      if(m>0&&m%5===0&&x>35&&x<W-35){
        out+=box(x-46,302,92,36,navy)+txt(x,328,21,m+" m",white,"middle",true);
      }
    }
    return out;
  }
  function hurdle(x,base,mark,s,frame,id){
    const name=decision(mark,frame);
    const accent=known(mark.touch,frame)?red:name==="Jump"?mint:gold;
    const w=s*.055,h=mark.cm*.01*s,y=base-h;
    let out=rect(x-w,y,2*w,h,accent,'stroke="'+dark+'" stroke-width="2"');
    for(let v=base-6;v>y+7;v-=11){
      out+=line([x-w+1,v],[x+w-1,v-4],Math.min(4,w),dark);
    }
    out+=line([x-w,y],[x+w,y],2.2,white)+line([x-w-4,base],[x+w+4,base],3,dark);
    const tight=s<21,label=(tight?"":"#"+id+"   ")+mark.cm+" cm";
    const a=tight?86:129;
    out+=box(x-a/2,base+10,a,31,navy)+txt(x,base+32,19,label,accent,"middle",true);
    if(s>66)out+=line([x-s*.74,y],[x+s*.74,y],2,gold,'stroke-dasharray="5 7" opacity=".66"');
    if(mark.touch>=0&&frame>=mark.touch&&frame-mark.touch<12){
      const k=(frame-mark.touch)/12;
      for(let n=0;n<7;n++){
        const angle=3.55+n*.38;
        const r=(.17+k*.37)*s;
        out+=line([x+Math.cos(angle)*r,y+Math.sin(angle)*r],
                  [x+Math.cos(angle)*(r+7),y+Math.sin(angle)*(r+7)],3,white,'opacity="'+fmt(1-k)+'"');
      }
    }
    return out;
  }
  function athlete(scene,j,frame){
    const c=scene.camera[frame],s=c.s,l=scene.lanes[j],a=pose(l,frame);
    const solo=scene.lens.startsWith("solo");
    const x=(a.x-c.left)*s,base=solo?799:554+j*251,p=a.p,b=colors[j];
    let out="";
    const near=l.marks.find(z=>known(z.seen,frame)&&!known(z.passed,frame));
    if(x>=-s*1.5&&x<=W+s*1.5){
      const points=[];
      for(let k=0;k<p.length;k+=4){
        points.push([[s*(p[k]-c.left),base-s*p[k+1]],[s*(p[k+2]-c.left),base-s*p[k+3]]]);
      }
      const r=s*(scene.cat?.71:.47)/(1+Math.max(0,a.floor));
      out+='<ellipse cx="'+fmt(x)+'" cy="'+(base+.6)+'" rx="'+fmt(r)+'" ry="'+fmt(2+s*.03)+'" fill="#310c17" opacity=".64"/>';
      out+=scene.cat?robot(points,b,s):biped(points,b,s);
    }
    for(const [z,mark] of l.marks.entries()){
      const xx=(mark.x-c.left)*s;
      if(xx>=-94&&xx<=W+94)out+=hurdle(xx,base,mark,s,frame,z+1);
    }
    const standing=frame<l.n-1||l.finish;
    if(x<-4||x>W+4){
      const left=x<0,at=left?114:W-114;
      return out+box(at-120,base-140,240,51,navy)+txt(at,base-107,23,
        (left?"◀   ":"")+a.x.toFixed(1)+" m"+(left?"":"   ▶"),b,"middle",true);
    }
    const event=l.marks.find(z=>[z.touch,z.credit].some(t=>known(t,frame)&&frame-t<26));
    let name=j?"ORANGE":"BLUE",col=b;
    if(!standing){name="FELL";col=red;}
    else if(event){
      const ok=event.touch<0||!known(event.touch,frame);
      name=ok?"JUMP":"CONTACT";col=ok?mint:red;
    }else if(near)name="READ "+near.read+" cm";
    const tagX=clamp(84,x,W-84),tagY=Math.max(base-(solo?432:194),base-s*a.top-62);
    // Move a close-up tag to a free side when the pose fills the vertical lane.
    const nearTop=base-s*a.top<tagY+44;
    let pos=tagX;
    if(nearTop){
      const lo=s*(Math.min(...a.p.filter((_,k)=>!(k%2)))-c.left);
      const hi=s*(Math.max(...a.p.filter((_,k)=>!(k%2)))-c.left);
      pos=lo>=207?lo-111:Math.min(W-84,hi+111);
      out+=line([pos,tagY+29],[clamp(18,x,W-18),tagY+31],1.2,b,'stroke-dasharray="5 6" opacity=".75"');
    }else out+=poly([[tagX-11,tagY+31],[tagX+11,tagY+31],[tagX,tagY+45]],navy);
    return out+box(pos-91,tagY,182,34,navy)+txt(pos,tagY+24,20,name,col,"middle",true);
  }
  function title(scene,j){
    const l=scene.lanes[j];
    const role=scene.labels[j].startsWith("race")?"RACE":"HEIGHT";
    return role+"   /   "+(l.constant?"READS "+l.constant:"TRUE");
  }
  function draw(scene,frame,rate=1){
    const c=scene.camera[frame],lanes=scene.lanes;
    const solo=scene.lens.startsWith("solo");
    let out=bg(c,solo);
    if(solo)out+=athlete(scene,Number(scene.lens.at(-1)),frame);
    else for(let j=0;j<2;j++)out+=athlete(scene,j,frame);
    out+=rect(0,0,W,93,navy)+rect(0,92,W,3,gold);
    for(let j=0;j<3;j++)out+=box(18+j*25,20,39,52,[colors[1],colors[0],"#c893ff"][j]);
    out+=txt(124,37,19,"THE IMPOSSIBLE OLYMPICS",white,"start",true)+txt(120,74,34,"SEVEN HURDLES",gold,"start",true);
    for(let j=0;j<2;j++){
      const l=lanes[j],x=432+j*430;
      const value=pose(l,frame).x;
      out+=rect(x,15,7,63,colors[j]);
      out+=txt(x+21,37,21,title(scene,j),colors[j],"start",true);
      out+=txt(x+19,74,32,value.toFixed(2)+" m",white,"start",true);
      out+=txt(x+376,48,33,score(l,frame)+" / 7",white,"end",true);
      out+=txt(x+376,75,17,frame>=l.n-1&&!l.finish?"FELL "+l.duration.toFixed(2)+" s":"JUMPS",frame>=l.n-1&&!l.finish?red:"#b3cae7","end",true);
    }
    out+=line([1282,18],[1282,73],2,"#365574");
    out+=txt(1321,40,20,scene.cat?"CAT":"BIPED",gold,"start",true)+txt(1321,73,20,rate+"×",white,"start",true);
    out+=txt(1567,51,39,(frame/50).toFixed(2)+" s",white,"end",true)+txt(1567,78,17,"START "+scene.data.key,"#b2d6f2","end");
    out+=rect(0,856,W,44,navy);
    const scope=solo?(scene.lens==="solo0"?"BLUE SOLO":"ORANGE SOLO"):scene.lens==="race"?"RACE":scene.lens.toUpperCase()+" CAMERA";
    out+=txt(24,885,19,scope+"   /   "+c.span.toFixed(1)+" m IN VIEW",gold,"start",true);
    out+=txt(802,885,19,"SAME START     /     "+(scene.data.level==="high"?"HIGH   30–42 cm":"MIXED   10–42 cm"),white,"middle",true);
    out+=txt(1574,885,18,"20 SECONDS     ·     7 SOLID BARRIERS","#b2d6f2","end");
    return out;
  }
  return {prepare,draw,definitions,score,decision,title,pose,decode,follow};
})();
if(typeof module!=="undefined")module.exports=seven;

