/* Two frozen policies and two independent rolls of the same simulator. */
"use strict";
const basin=(()=>{
  const art=typeof module==="undefined"?fieldView.art:require("./joints.js").art;
  const {fmt,line,box,dot,txt}=art;
  const colors=["#ff8b49","#4edbff"],gold="#ffcc40",navy="#041837",blue="#b8ddfe";
  const pretty=(x,n=2)=>Math.abs(x)<.5*10**-n?(0).toFixed(n):x.toFixed(n);
  function unpack(heat){
    const bytes=atob(heat.poses);
    if(bytes.length!==1001*12*2||heat.values.length!==501)throw Error("Incomplete swim");
    const source=new DataView(Uint8Array.from(bytes,c=>c.charCodeAt(0)).buffer);
    const poses=Array.from({length:1001},(_,t)=>Array.from({length:6},(_,j)=>{
      const i=t*24+4*j;
      return [source.getInt16(i,true)*.001,source.getInt16(i+2,true)*.001];
    }));
    return {...heat,poses};
  }
  function prepare(data,seed,discount){
    const pool=data.swimmers.filter(t=>t.seed===seed&&t.training===discount);
    if(pool.length!==2||pool[0].objective!=="root"||pool[1].objective!=="body")throw Error("No training pair");
    const lanes=pool.map(unpack);
    for(let j=0;j<6;j++)for(let k=0;k<2;k++){
      if(lanes[0].poses[0][j][k]!==lanes[1].poses[0][j][k])throw Error("Mismatched starting poses");
    }
    const points=lanes.flatMap(l=>l.poses.flat());
    const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
    const a=Math.min(...xs)-.19,b=Math.max(...xs)+.19,lo=Math.min(...ys)-.19,hi=Math.max(...ys)+.19;
    const scale=Math.min(940/(b-a),218/(hi-lo),136);
    const x=295+(.17*(940-scale*(b-a))-a*scale);
    const y0=268+(lo+hi)*scale*.5;
    return {seed,discount,lanes,x,y0,scale,key:pool[0].key};
  }
  function series(v,which,mode){
    const index=which==="root"?1:0;
    if(mode==="distance")return v.map(r=>r[index]);
    const discount=Number(mode);
    if(![.99,1].includes(discount))throw Error("Bad discount");
    const y=[0];
    for(let k=1;k<v.length;k++){
      const d=v[k][index]-v[k-1][index]-v[k][2];
      y.push(y[k-1]+discount**(k-1)*d);
    }
    return y;
  }
  function rescored(scene,which,mode){
    const curves=scene.lanes.map(t=>series(t.values,which,mode));
    const lo=Math.min(0,...curves.flat()),hi=Math.max(.2,...curves.flat());
    const step=hi-lo>4?2:hi-lo>2?1:.5;
    const floor=Math.floor(lo/step)*step,top=Math.ceil(hi/step)*step;
    const px=k=>395+1060*k/500;
    const py=v=>850-151*(v-floor)/(top-floor);
    const trace=curves.map(y=>y.map((v,k)=>fmt(px(k))+","+fmt(py(v))));
    let grid="";
    for(let i=0;i<=500;i+=125){
      const x=px(i);
      grid+=line([x,695],[x,852],1,"#2a496a")+txt(x,884,20,i/25+" s",blue,"middle");
    }
    for(let v=floor;v<=top;v+=step){
      const y=py(v);
      grid+=line([390,y],[1455,y],v===0?2:1,v===0?"#7093b4":"#2b4768")+txt(378,y+6,19,String(v),blue,"end");
    }
    return {...scene,which,mode,curves,trace,grid,px,py};
  }
  function cross(pt){
    let s="";
    for(const [w,c] of [[8,navy],[4,gold]]){
      s+=line([pt[0]-11,pt[1]],[pt[0]+11,pt[1]],w,c)+line([pt[0],pt[1]-11],[pt[0],pt[1]+11],w,c);
    }
    return s;
  }
  function white(pt){
    return '<circle cx="'+fmt(pt[0])+'" cy="'+fmt(pt[1])+'" r="13.5" fill="none" stroke="'+navy+'" stroke-width="7"/>'+
           '<circle cx="'+fmt(pt[0])+'" cy="'+fmt(pt[1])+'" r="13.5" fill="none" stroke="white" stroke-width="3.2"/>';
  }
  function draw(r,t){
    const {scale:s,x,y0,lanes,which,mode,curves,grid,px,py,trace}=r;
    const j=Math.floor(t/2),label=which==="body"?"BODY":"ROOT",dist=mode==="distance";
    let out=box(-46,11,529,91,navy)+txt(23,47,22,"THE IMPOSSIBLE OLYMPICS","white","start",true)+txt(22,85,33,"WHICH POINT WINS?",gold,"start",true);
    out+=box(508,18,481,74,navy)+white([562,55])+txt(590,64,24,"Root origin")+cross([772,55])+txt(798,64,24,"Body centre",gold);
    out+=box(1021,11,547,91,navy)+txt(1067,50,23,"START "+r.key,blue)+txt(1067,81,20,"SEED "+r.seed,"white");
    out+=txt(1460,69,45,pretty(t/50)+" s","white","end",true);
    for(let i=0;i<2;i++){
      const a=lanes[i],c=colors[i],upper=142+253*i,y=y0+253*i;
      const loc=p=>[x+p[0]*s,y-p[1]*s];
      const p=a.poses[t].map(loc);
      out+=line([270,y],[1241,y],2,"white",'stroke-dasharray="8 12" opacity=".42"');
      out+=line([x,upper+8],[x,upper+238],3,"white",'opacity=".8"');
      for(let n=-2;n<17;n++){
        const cx=x+s*n;
        if(cx>=292&&cx<=1214){
          out+=line([cx,upper+223],[cx,upper+235],2.5,"white");
        }
      }
      const path=[];
      for(let k=0;k<=t;k+=4)path.push(loc(a.poses[k][5]).map(fmt).join(","));
      path.push(p[5].map(fmt).join(","));
      out+='<polyline points="'+path.join(" ")+'" fill="none" stroke="'+gold+'" stroke-width="2.4" opacity=".87"/>';
      for(let age=24;age<=100&&age<=t;age+=19){
        const [ox,oy]=loc(a.poses[t-age][3]);
        out+=dot([ox,oy],2.4,"#d8faff");
      }
      for(let n=2;n>=0;n--){
        out+=line(p[n],p[n+1],.2*s+4,navy)+line(p[n],p[n+1],s*.2,c)+line(p[n],p[n+1],s*.06,"white",'opacity=".33"');
      }
      for(let n=0;n<4;n++)out+=dot(p[n],s*.078,navy)+dot(p[n],s*.043,"white");
      out+=line(p[1],p[4],2.5,"white",'stroke-dasharray="5 6"')+white(p[4])+cross(p[5]);
      out+=box(-41,upper+45,313,151,navy)+txt(25,upper+86,23,"TRAINED ON",blue);
      out+=txt(23,upper+135,43,a.objective.toUpperCase(),c,"start",true)+txt(26,upper+174,22,"γ = "+r.discount,"white");
      out+=box(1255,upper+45,294,151,navy);
      for(let n=0;n<2;n++){
        const key=n?"root":"body",col=which===key?(n?"white":gold):blue;
        out+=txt(1305,upper+99+57*n,20,n?"Root":"Body",col)+txt(1476,upper+100+57*n,26,pretty(a.values[j][n])+" m",col,"end",true);
      }
    }
    for(let m=0;m<18;m+=2)if(x+m*s<=1214){
      out+=box(x+m*s-41,378,82,34,navy)+txt(x+m*s,401,20,m+" m","white","middle");
    }
    out+=txt(28,693,24,label+(dist?" DISTANCE":" RETURN × Δt"),gold,"start",true);
    out+=txt(28,722,19,dist?"Forward metres":"Scoring γ = "+Number(mode),blue);
    out+=grid;
    for(let i=0;i<2;i++){
      const score=curves[i][j];
      out+=txt(28,781+64*i,24,i?"Blue":"Orange",colors[i]);
      out+=txt(286,782+64*i,37,pretty(score),colors[i],"end",true);
      out+='<polyline points="'+trace[i].slice(0,j+1).join(" ")+'" stroke="'+colors[i]+'" stroke-linejoin="round" stroke-width="3.6" fill="none"/>';
      out+=dot([px(j),py(score)],6.5,colors[i]);
    }
    return out;
  }
  return {unpack,prepare,rescored,series,draw,pretty};
})();
if(typeof module!=="undefined")module.exports=basin;
