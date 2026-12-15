/* Draw solver coordinates. Switching to stride view centres each lane separately. */
"use strict";
const notices=(()=>{
  const view=typeof module==="undefined"?fieldView.art:require("./joints.js").art;
  const {fmt,txt,biped,line,box,dot}=view;
  const ice="#52deff",hot="#ff924f",gold="#ffd251",rim="#041a39",lilac="#d094ff";
  const codes=["Earth","Moon","Ice","Sleepy leg"];
  const names=["EARTH","25% GRAVITY","5% FRICTION","35% LEFT DRIVE"];
  const tags=["WARNED","SILENT","EARTH"];
  const colors=[ice,hot,lilac];
  const fmt2=(x,d=2)=>Math.abs(x)<.5*10**-d?(0).toFixed(d):x.toFixed(d);
  function unpack(a){
    const str=atob(a.poses);
    if(str.length!==1001*56||a.x.length!==1001||a.gap.length!==1001)throw Error("Incomplete runner");
    const bytes=new DataView(Uint8Array.from(str,c=>c.charCodeAt(0)).buffer);
    const p=i=>[bytes.getInt16(i,true)*.001,bytes.getInt16(i+2,true)*.001];
    const poses=Array.from({length:1001},(_,i)=>Array.from({length:7},(_,j)=>{
      const k=56*i+8*j;
      return [p(k),p(k+4)];
    }));
    return {...a,poses,x:a.x.map(i=>i*.001),stop:a.last/500};
  }
  function scene(data,event,delay){
    const all=data[event],s=all.scenes.find(a=>a.offset===125*delay);
    const lanes=[s.warned,s.silent,all.earth].map(unpack);
    if(new Set(lanes.map(l=>l.sha256)).size!==1)throw Error("Different weights");
    const plan=s.plan.map(([step,w])=>[step/125,w]);
    const maxX=Math.max(...lanes.flatMap(l=>l.x));
    const minX=Math.min(...lanes.flatMap(l=>l.x));
    // The scale and centre are common to the three lanes by default.
    const cam=lanes[0].x.map((x,t)=>{
      const a=lanes.map(l=>l.x[t]),far=Math.max(...a),near=Math.min(...a);
      return {mid:(far+near)*.5,span:far-near};
    });
    const smoothed=cam.map((c,i)=>{
      const group=cam.slice(Math.max(0,i-17),Math.min(i+18,cam.length));
      const sum=group.reduce((a,b)=>a+b.mid,0);
      const span=Math.max(...group.map(q=>q.span));
      return {mid:sum/group.length,scale:Math.min(78,895/(span+2.5))};
    });
    return {event,lanes,plan,source:all.source,key:all.key,cam:smoothed,
            first:s.early==null?null:s.early/125,lower:Math.floor(Math.min(0,minX)/5)*5,
            upper:Math.max(10,Math.ceil((maxX+.01)/10)*10)};
  }
  function at(s,f){
    const t=f/50;
    let world=0,to=-1,left=0;
    for(const [start,w] of s.plan){
      if(start<=t)world=w;
      else if(start-t<=2){
        to=w;left=start-t;break;
      }
    }
    return {t,world,to,left};
  }
  function speed(l,i){
    const j=Math.max(i-10,0);
    return i?50*(l.x[i]-l.x[j])/(i-j):0;
  }
  function ribbon(s,i){
    let out='<rect x="0" y="760" width="1500" height="160" fill="'+rim+'"/>';
    const xx=x=>253+(x-s.lower)/(s.upper-s.lower)*1180;
    const top=787;
    out+=txt(30,top+9,23,"METRES",gold);
    for(let x=s.lower;x<=s.upper;x+=10){
      out+=txt(xx(x),top+8,21,x,"#bbdef9","middle");
      out+=line([xx(x),top+19],[xx(x),top+121],1,"#4d6883");
    }
    s.lanes.forEach((l,j)=>{
      const y=top+37+33*j,col=colors[j];
      out+=txt(30,y+7,20,tags[j],col)+line([xx(s.lower),y],[xx(s.upper),y],3,"#3b546e")+
        line([xx(0),y],[xx(l.x[i]),y],6,col)+dot([xx(l.x[i]),y],9,col);
    });
    return out;
  }
  function draw(s,i,stride=false){
    const {t,world,to,left}=at(s,i);
    const scale=stride?78:s.cam[i].scale;
    let out=box(-20,0,545,80,rim)+txt(30,50,32,"THE WARNING TEST", "white","start",true);
    const subtitle=names[world];
    out+=box(526,13,437,60,rim)+txt(745,54,30,subtitle,gold,"middle",true);
    out+=box(1246,0,280,77,rim)+txt(1462,53,39,fmt2(t)+" s","white","end",true);
    const status=stride?"TORSO VIEW   /   SEE METRES BELOW":"SHARED SCALE   /   "+fmt2(1500/scale,0)+" m VIEW";
    out+=box(991,95,531,52,rim)+txt(1471,128,21,status,"#e4f8ff","end");
    const flash=to<0?"":codes[to].toUpperCase()+" IN "+fmt2(left,1)+" s";
    for(let j=0;j<3;j++){
      const l=s.lanes[j],y=330+j*200;
      const col=colors[j],m=l.x[i],focus=stride?m:s.cam[i].mid;
      const gone=t>=l.stop&&!l.finish;
      const pos=v=>751+scale*(v-focus);
      const coords=l.poses[i].map(seg=>seg.map(([x,z])=>[pos(m+x),y-scale*z]));
      const h=Math.max(0,l.gap[i]/1000);
      const step=scale<24?5:scale<51?2:1;
      for(let d=Math.floor((focus-755/scale)/step)*step;pos(d)<1520;d+=step){
        const pt=pos(d);
        out+=line([pt,y+20],[pt+4,y+6],3,"#fff",'opacity=".80"');
        if(d>=0&&d%5===0&&pt>265&&pt<1230){
          out+=txt(pt+12,y+20,17,d,"#ffffff");
        }
      }
      const w=scale*(.4+.3*Math.exp(-4*h));
      out+='<ellipse cx="'+fmt(pos(m))+'" cy="'+fmt(y+2)+'" rx="'+fmt(w)+'" ry="'+fmt(.084*scale)+'" fill="#001632" opacity="'+fmt(.47-.28*Math.min(h,.6))+'"/>';
      out+=biped(coords,col,scale);
      const status=gone?"FELL AT "+fmt2(l.stop)+" s":t===20?"FINISHED":j===0&&flash?flash:j===2?"UNCHANGED":names[world];
      out+=box(-21,y-137,286,101,rim)+txt(25,y-94,35,tags[j],col,"start",true)+
            txt(25,y-59,21,status,gone?hot:j===0&&flash?gold:"white");
      out+=box(1247,y-138,280,104,rim)+txt(1464,y-92,37,fmt2(m)+" m","white","end",true)+
            txt(1464,y-56,25,gone?"STOPPED":i===0?"START":fmt2(speed(l,i))+" m/s",gone?hot:col,"end");
    }
    return out+ribbon(s,i);
  }
  return {scene,at,draw,fmt2,speed,names,codes};
})();
if(typeof module!=="undefined")module.exports=notices;
