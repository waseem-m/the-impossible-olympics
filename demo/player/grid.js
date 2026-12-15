/* Draw the locked height sweep, using a separate set of starts from the clips. */
"use strict";
const heightCurve=(()=>{
  const x0=57,x1=619,y0=30,y1=240;
  const ink="#c0d6f2",bright="#fff",blue="#61deff",red="#ff8e62",gold="#ffcf52";
  const X=h=>x0+(x1-x0)*(h-10)/32;
  const num=n=>Number(n.toFixed(2));
  const signed=n=>(n>0?"+":"")+n.toFixed(1);
  const text=(x,y,s,c=ink,anchor="middle",size=15,w=700)=>'<text font-family="Lato,Arial,sans-serif" font-size="'+size+'" font-weight="'+w+'" fill="'+c+'" text-anchor="'+anchor+'" x="'+num(x)+'" y="'+num(y)+'">'+s+'</text>';
  const line=(x,y,a,b,color,w=1,extra="")=>'<line x1="'+num(x)+'" y1="'+num(y)+'" x2="'+num(a)+'" y2="'+num(b)+'" stroke="'+color+'" stroke-width="'+w+'" '+extra+'/>';
  function draw(entry,h,score){
    const pp=entry.points,at=pp.find(r=>r.h===h);
    if(!at)throw Error("No record for the selected height");
    const top=score?100:Math.max(60,Math.ceil(Math.max(...pp.map(r=>r.marker_cm+r.marker_se))/20)*20);
    const Y=n=>y1-(n/top)*(y1-y0);
    const x=X(h),align=h<16?"start":h>36?"end":"middle";
    let s="";
    for(let i=0;i<=4;i++){
      const label=i*top/4,y=Y(label);
      s+=line(x0,y,x1,y,"#294868",1.15)+text(x0-10,y+5,label+(score?"%":""),ink,"end");
    }
    for(const k of [10,14,18,22,26,30,34,38,42]){
      s+=line(X(k),y1+1,X(k),y1+6,ink)+text(X(k),y1+25,k);
    }
    s+=text((x0+x1)*.5,296,score?"Physical bar height in cm":"Height reading in cm");
    if(!score){
      const edges=(k,sign)=>num(X(k.h))+","+num(Y(Math.max(0,k.marker_cm+sign*k.marker_se)));
      const band=pp.map(k=>edges(k,1)).concat(pp.slice().reverse().map(k=>edges(k,-1))).join(" ");
      s+='<polygon points="'+band+'" fill="'+blue+'" opacity=".19"/>';
      const base=pp.find(p=>p.h===12).marker_cm;
      s+=line(x0,Y(base),x1,Y(base),ink,1.7,'stroke-dasharray="5 5"');
    }
    function trend(key,c,dash){
      const coord=p=>Y(score?100*p[key]/p.n:p[key]);
      const list=pp.map(p=>num(X(p.h))+","+num(coord(p))).join(" ");
      let art='<polyline points="'+list+'" fill="none" stroke="'+c+'" stroke-width="3.5" stroke-linejoin="round" '+(dash?'stroke-dasharray="7 5"':"")+'/>';
      for(const p of pp)art+='<circle cx="'+num(X(p.h))+'" cy="'+num(coord(p))+'" fill="'+c+'" r="2.6"/>';
      return art;
    }
    if(score)s+=trend("fixed",red,true);
    s+=trend(score?"jumps":"marker_cm",blue,false);
    s+=line(x,y0-6,x,y1,gold,1.8)+text(x,16,h+" cm",gold,align,17,900);
    function ring(y,c,r){
      return '<circle cx="'+num(x)+'" cy="'+num(y)+'" fill="#0d2342" stroke-width="3.2" stroke="'+c+'" r="'+r+'"/>';
    }
    if(score)s+=ring(Y(100*at.fixed/at.n),red,8.5);
    s+=ring(Y(score?100*at.jumps/at.n:at.marker_cm),blue,5);
    return s;
  }
  function mount(db,choose){
    const get=id=>document.getElementById(id),panel=get("grid"),who=get("policy");
    if(!panel||!db||db.practice)return ()=>{};
    const cap=task=>task==="cat"?"Cat":"Biped";
    for(const [key,entry] of Object.entries(db.data)){
      const option=document.createElement("option");
      option.value=key;option.textContent=cap(entry.task)+" · "+(entry.role==="race"?"Course specialist":"Height specialist");
      who.append(option);
    }
    panel.hidden=false;
    let current="",h=40;
    function select(k){
      choose(Math.min(42,Math.max(10,Math.round(k))));
    }
    const inputs=get("probe-height");
    inputs.oninput=()=>select(Number(inputs.value));
    for(const id of ["shape","success"]){
      const chart=get(id);
      chart.onclick=ev=>{
        const rect=chart.getBoundingClientRect();
        select(10+32*(648*(ev.clientX-rect.left)/rect.width-x0)/(x1-x0));
      };
    }
    function render(){
      const d=db.data[who.value],r=d.points[h-10];
      inputs.value=h;get("grid-cm").textContent=h+" cm";
      get("grid-source").textContent="Policy "+d.source+" · 24 paired development starts per point. The two plots use the same starts.";
      get("shape").innerHTML=draw(d,h,false);
      get("success").innerHTML=draw(d,h,true);
      get("lift-reading").textContent=r.marker_cm.toFixed(1)+" cm peak gap";
      get("lift-detail").textContent="Change from 12 cm reading "+signed(r.change_cm)+" cm (paired SE "+r.change_se.toFixed(1)+" cm). "+r.crossed+" of "+r.n+" crossed the marker.";
      get("actual-reading").innerHTML='<span class="blue">'+r.jumps+' of '+r.n+' true</span><span class="red">'+r.fixed+' of '+r.n+' fixed</span>';
      get("actual-detail").textContent="Correct information rescued "+r.rescued+" jumps and lost "+r.lost+". Outcomes matched on "+(r.n-r.rescued-r.lost)+" starts.";
    }
    who.onchange=render;
    return (dbClip,k)=>{
      if(current!==dbClip.source){
        const same=Object.entries(db.data).find(([key,d])=>d.source===dbClip.source);
        who.value=same?same[0]:dbClip.task+"/teach";
        current=dbClip.source;
      }
      h=k;render();
    };
  }
  return {draw,mount};
})();
if(typeof module!=="undefined")module.exports=heightCurve;

