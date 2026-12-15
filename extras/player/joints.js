/* Geometry-only SVG renderer. Neither this file nor the controls produce a motor command. */
"use strict";
const fieldView=(()=>{
  const navy="#041939", rim="#061326", gold="#ffcc3c", hot="#ff704d", mint="#5afbd4", ice="#64dcff";
  const fmt=v=>Number(v.toFixed(2)), pair=a=>fmt(a[0])+","+fmt(a[1]);
  const plus=(p,d,e=0)=>[p[0]+d,p[1]+e];
  const line=(a,b,w,c,extra="")=>'<line x1="'+fmt(a[0])+'" x2="'+fmt(b[0])+'" y1="'+fmt(a[1])+'" y2="'+fmt(b[1])+'" stroke="'+c+'" stroke-width="'+fmt(w)+'" stroke-linecap="round" '+extra+'/>';
  const dot=(a,r,c)=>'<circle cx="'+fmt(a[0])+'" cy="'+fmt(a[1])+'" r="'+fmt(r)+'" fill="'+c+'"/>';
  const poly=(pts,c,edge="",width=0)=>'<polygon points="'+pts.map(pair).join(' ')+'" fill="'+c+'" stroke="'+(edge||"none")+'" stroke-width="'+width+'"/>';
  const box=(x,y,w,h,c)=>poly([[x+21,y],[x+w,y],[x+w-21,y+h],[x,y+h]],c);
  const txt=(x,y,size,value,c="white",anchor="start",lean=false)=>'<text x="'+fmt(x)+'" y="'+fmt(y)+'" font-family="Lato,DejaVu Sans,sans-serif" font-weight="900" font-style="'+(lean?"italic":"normal")+'" font-size="'+size+'" text-anchor="'+anchor+'" fill="'+c+'">'+value+'</text>';
  function axis(a,b,s){
    const x=b[0]-a[0],y=b[1]-a[1],k=s/Math.max(1.e-7,Math.hypot(x,y));
    return (p,u,v)=>[p[0]+k*(x*u-y*v),p[1]+k*(y*u+x*v)];
  }
  function robot(ps,c,s){
    let out="";
    const plate=(a,b,w,t)=>{
      out+=line(a,b,(w+.039)*s,rim)+line(a,b,w*s,t)+line(a,b,w*.45*s,'#FFFFFF','opacity=".17"');
    };
    for(const i of [2,3,5,6])plate(...ps[i],.103,[2,5].includes(i)?c:"#46586c");
    for(const i of [4,7]){plate(...ps[i],.099,c);out+=line(...ps[i],.046*s,rim);}
    for(const i of [2,3,5,6])out+=dot(ps[i][i<5?0:1],.046*s,"#243651");
    const [head,tail]=ps[0], offset=axis(tail,head,s),h=ps[1][1];
    plate(...ps[1],.128,c);plate(tail,head,.145,c);
    out+=line(offset(head,0,-.047),offset(tail,0,-.047),.016*s,"#ffffff",'opacity=".65"');
    for(const x of [.31,.405,.5])out+=line(offset(tail,x-.035,-.045),offset(tail,x+.015,.045),.031*s,rim);
    for(const joint of [head,tail])out+=dot(joint,.098*s,rim)+dot(joint,.058*s,"white");
    for(const u of [-.125,.044])out+=poly([offset(h,u-.04,-.068),offset(h,u-.07,-.289),offset(h,u+.08,-.081)],c,rim,s*.016);
    plate(offset(h,-.026,0),offset(h,.035,0),.252,c);
    out+=line(offset(h,-.046,-.015),offset(h,.155,-.015),.127*s,rim);
    return out+dot(offset(h,.089,-.015),.026*s,"#fff400")+line(offset(h,.117,-.057),offset(h,.142,-.042),.013*s,"white");
  }
  function biped(ps,c,s){
    let out="";
    for(const i of [4,5,6,1,2,3,0]){
      const [a,b]=ps[i], w=(i?.115:.22)*s;
      out+=line(a,b,w+4,rim)+line(a,b,w,c);
      if(i>=4)out+=line(a,b,w,navy,'opacity=".45"');
      out+=dot(a,.42*w,"#fff");
    }
    const [low,hi]=ps[0],offset=axis(low,hi,s),p=offset(hi,.083,0);
    return out+dot(p,.143*s+2,rim)+dot(p,.143*s,c)+line(offset(p,0,-.055),offset(p,0,.105),.10*s,rim)+dot(offset(p,0,.075),.023*s,gold);
  }
  function bar(center,y,h,s,status){
    const w=.055*s,top=y-s*h/100,c=status==="hit"?hot:status==="passed"?mint:gold;
    let z=line([center-143,top],[center+142,top],2,gold,'stroke-dasharray="6 9" opacity=".84"');
    z+=poly([[center-w,y],[center-w,top],[center+w,top],[center+w,y]],c,rim,2);
    for(let p=y-5;p>top+6;p-=11)z+=line([center-w+1,p],[center+w-1,p-5],3.4,rim);
    return z+line([center-w,top],[center+w,top],2.8,"white")+line([center-w-4,y],[center+w+4,y],3,rim);
  }
  function stateAt(row,i){
    if(row.impact>=0&&i>=row.impact)return "hit";
    if(row.passed>=0&&i>=row.passed)return "passed";
    return "";
  }
  function compare(db,h,physical){
    const clip=db.clips[h-10];
    if(!clip||clip.cm!==h)throw Error("Mismatched clip and bar");
    if(!physical)return clip;
    const lanes=[clip.lanes[0],db.clips[2].lanes[0]];
    if(lanes[0].cue!==lanes[1].cue||lanes[0].start!==lanes[1].start)throw Error("Cues out of sync");
    return {cm:h,physical:true,lanes};
  }
  // Crop the current collision geometry. The exported positions are capsule
  // endpoints in millimetres. The same camera and scale serve both lanes.
  const bounds=new WeakMap();
  const root=q=>(q[0]+q[2])/2000;
  function envelope(cat,lane){
    if(bounds.has(lane))return bounds.get(lane);
    const ft=cat?[16,28]:[12,24],rad=cat?.046:.060;
    let up=.46,down=.045,side=.55;
    for(const p of lane.poses){
      const x=root(p);
      for(const j of ft){
        up=Math.max(up,p[j+1]/1000+rad,p[j+3]/1000+rad);
        down=Math.max(down,rad-p[j+1]/1000,rad-p[j+3]/1000);
        side=Math.max(side,Math.abs(p[j]/1000-x)+rad,Math.abs(p[j+2]/1000-x)+rad);
      }
    }
    const box={up,down,side};
    bounds.set(lane,box);
    return box;
  }
  function footView(db,clip,frame){
    // Fit the full height of both sets of feet for the whole replay. Only
    // horizontal separation can require further widening during playback.
    const [a,b]=clip.lanes.map(l=>envelope(db.task==="cat",l));
    const up=Math.max(a.up,b.up),down=Math.max(a.down,b.down);
    const positions=clip.lanes.map(l=>root(l.poses[Math.min(frame,l.poses.length-1)]));
    const mid=(positions[0]+positions[1])*.5;
    const centre=Math.sign(mid)*Math.max(0,Math.abs(mid)-.34);
    const span=Math.abs(positions[0]-positions[1]);
    const extent=span/2+.34+Math.max(a.side,b.side);
    const scale=Math.min(307,448/extent,252/(up+down));
    return {scale,centre,drop:8+scale*down};
  }
  function feet(db,clip,frame){
    const inkColor="#abc6df";
    const at=lane=>Math.min(frame,lane.poses.length-1);
    const {scale,centre,drop}=footView(db,clip,frame);
    const x=v=>fmt(752+(v-centre)*scale),bx=x(0);
    const cat=db.task==="cat";
    const radii=cat?[46,46,46,46,46,46,46,46]:[50,50,40,60,50,40,60];
    const foot=cat?[4,7]:[3,6];
    const order=cat?[0,1,2,3,5,6,4,7]:[0,4,5,1,2,6,3];
    let art='<rect width="1500" height="760" fill="#051633" opacity=".70"/>';
    const clock=clip.lanes[0].start+frame*.01;
    art+=box(-35,20,526,91,navy)+txt(29,57,20,"THE IMPOSSIBLE OLYMPICS","#fff","start",true)+txt(28,96,34,"FOOT CAMERA",gold,"start",true);
    art+=box(516,37,503,58,navy)+txt(766,76,24,"PHYSICAL CAPSULES   /   10 CM GRID","#fff","middle",true);
    art+=box(1097,20,476,91,navy)+txt(1466,59,31,clock.toFixed(2)+" s","#fff","end",true);
    art+=txt(1466,93,20,"START "+db.key+(db.key===81001?"   /   STANDARD":"   /   SELECTED"),gold,"end");
    for(let r=0;r<2;r++){
      const row=clip.lanes[r],i=at(row),p=row.poses[i],status=stateAt(row,i);
      const top=150+305*r,bottom=top+267,base=bottom-drop,c=r?("#ff8646"):ice;
      const h=r&&clip.physical?12:clip.cm,reading=r?12:clip.cm;
      const z=base-scale*h/100,flag=status==="hit"?hot:status==="passed"?mint:gold;
      const rect=(x0,y,w,a,fill)=>'<rect x="'+fmt(x0)+'" y="'+fmt(y)+'" width="'+fmt(w)+'" height="'+fmt(a)+'" fill="'+fill+'"/>';
      art+='<defs><clipPath id="zone'+r+'">'+rect(290,top,916,267,"white")+'</clipPath></defs>';
      art+=rect(0,top,1500,267,navy)+rect(291,top,915,267,"#122f50");
      art+=txt(28,top+54,22,r&&!clip.physical?"FIXED SENSOR":"TRUE SENSOR",c);
      art+=txt(28,top+114,45,frame>=row.cue?reading+" cm":"Waiting","#fff","start",true);
      art+=txt(28,top+173,20,"SOLID BAR",inkColor);
      art+=txt(28,top+217,32,h+" cm",gold,"start",true);
      art+=txt(1469,top+54,21,"FLOOR GAP",inkColor,"end");
      art+=txt(1469,top+114,41,Math.max(0,row.z[i]*.1).toFixed(1)+" cm","#fff","end",true);
      const out=status==="hit"?"BAR HIT":row.jump&&i>=row.land&&row.land>=0&&status==="passed"?"JUMP":status==="passed"?"PASSED":i===row.poses.length-1&&row.fellEarly?"FELL":"IN PLAY";
      art+=txt(1469,top+201,26,out,status?flag:c,"end",true);
      for(let j=0;j*scale*.1<=base-top-8;j+=scale>=132?2:4)art+=txt(272,base-j*scale*.1+5,15,j*10,inkColor,"end");
      art+='<g clip-path="url(#zone'+r+')">';
      if(scale>=82){
        for(let i0=Math.floor((centre-472/scale)*10);i0<=(centre+472/scale)*10;i0++){
          const u=x(i0/10);
          art+=line([u,top],[u,bottom],1,"#294765");
        }
        for(let j=1;j*scale*.1<=base-top;j++){
          const y=base-j*scale*.1;
          art+=line([290,y],[1206,y],1,"#395672");
        }
      }
      art+=line([290,base],[1206,base],2.5,"#edf4fa");
      if(bx<290||bx>1206){
        const right=bx>1206;
        const t=right?1156:338;
        art+=poly([[t,base-56],[t+(right?21:-21),base-39],[t,base-22]],gold);
        art+=txt(right?t-12:t+12,base-33,18,"BAR",gold,right?"end":"start");
      }else{
        const w=scale*.055;
        art+=line([290,z],[1206,z],1.8,flag,'stroke-dasharray="8 7" opacity=".84"');
        art+=rect(bx-w,z,2*w,base-z,flag);
        for(let y=z+10;y<=base-5;y+=16)art+=line([bx-w*.83,y+3],[bx+w*.83,y-4],4.2,navy);
        art+=line([bx-w,z],[bx+w,z],2,"white");
      }
      for(const j of order){
        const a=[x(p[j*4]/1000),base-p[j*4+1]/1000*scale];
        const b=[x(p[j*4+2]/1000),base-p[j*4+3]/1000*scale];
        const width=radii[j]*.002*scale;
        const shade=foot.includes(j)?c:j>=4?"#6989ac":"#9cb6cb";
        art+=line(a,b,width,shade);
        if(width>4)art+=line(a,b,width-3,navy,'opacity=".35"');
        art+=line(a,b,2,shade)+dot(a,3.2,"white")+dot(b,3.2,"white");
      }
      art+='</g>';
    }
    return art;
  }

  function draw(db,clip,frame,lens=false){
    if(lens)return feet(db,clip,frame);
    let art="";
    const s=db.task==="cat"?115:102, anchor=857;
    const first=clip.lanes[0], t=first.start+frame*.01;
    art+=box(-42,23,537,94,navy)+txt(32,60,21,"THE IMPOSSIBLE OLYMPICS","#fff","start",true)+txt(31,99,35,"THE HEIGHT TEST",gold,"start",true);
    art+=box(1120,20,450,92,navy)+txt(1466,61,32,t.toFixed(2)+" s", "white","end",true)+txt(1466,93,20,"START "+db.key+(db.key===81001?"   /   STANDARD":"   /   SELECTED"),gold,"end");
    const flag=frame<first.cue?"BEFORE THE READING":clip.physical?clip.cm+" CM    /    12 CM":"FIRST BAR    /    "+clip.cm+" CM";
    art+=box(579,31,381,57,navy)+txt(770,69,24,flag,"white","middle",true);
    for(let r=0;r<2;r++){
      const lane=clip.lanes[r],last=lane.poses.length-1;
      const i=Math.min(frame,last),p=lane.poses[i],status=stateAt(lane,i),lower=r===1;
      const trueHeight=lower&&clip.physical?12:clip.cm;
      const base=456+r*270,col=lower?"#ff8646":ice;
      const points=[];
      for(let j=0;j<p.length;j+=4)points.push([[anchor+p[j]*s/1000,base-p[j+1]*s/1000],[anchor+p[j+2]*s/1000,base-p[j+3]*s/1000]]);
      const x=(points[0][0][0]+points[0][1][0])*.5;
      for(let a=Math.max(0,i-38);a<i;a+=4){
        const q=lane.poses[a], z=[anchor+(q[0]+q[2])*s/2000, base-(q[1]+q[3])*s/2000];
        if(q[0]+q[2]<-3400||q[0]+q[2]>3200)continue;
        art+=dot(z,4,navy)+dot(z,2.5,"white");
      }
      const shadow=Math.max(12,(db.task==="cat"?.74:.45)*s-Math.max(0,lane.z[i])*.024);
      art+='<ellipse cx="'+fmt(x)+'" cy="'+(base+1)+'" rx="'+fmt(shadow)+'" ry="5.5" fill="#330f1b" opacity=".62"/>';
      art+=db.task==="cat"?robot(points,col,s):biped(points,col,s);
      art+=bar(anchor,base,trueHeight,s,status);
      art+=box(-64,base-186,346,144,navy)+box(219,base-186,34,144,col);
      art+=txt(26,base-145,20,lower&&!clip.physical?"FIXED SENSOR":"TRUE SENSOR",col);
      art+=txt(26,base-96,39,frame>=lane.cue?(lower?12:clip.cm)+" cm":"Waiting","white","start",true);
      art+=txt(26,base-64,18,"BAR   "+trueHeight+" CM","#b3cde8");
      let title="Floor gap",value=(Math.max(0,lane.z[i])*.1).toFixed(1)+" cm",color="white";
      if(status==="hit"){title="Bar hit";value="Contact";color=hot;}
      else if(lane.jump&&status==="passed"&&i>=lane.land&&lane.land>=0){
        title="Verified jump";value=lane.flight.toFixed(2)+" s flight";color=mint;
      }else if(status==="passed"&&!lane.jump){title="Clean pass";value="No jump";}
      else if(i===last&&lane.fellEarly){title="Fell";value="Run ended";color=hot;}
      {
        const left=x>1092, dx=left?-863:0;
        art+=box(1217+dx,base-151,left?318:353,107,navy)+txt(1463+dx,base-108,24,title,color,"end",true)+txt(1463+dx,base-72,24,value,"white","end");
      }
    }
    return art;
  }
  return {draw,compare,footView,art:{robot,biped,bar,fmt,box,txt,line,dot,poly}};
})();
if(typeof module!=="undefined")module.exports=fieldView;
