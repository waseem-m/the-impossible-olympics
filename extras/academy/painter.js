function text(s,x,y,font,color=WHITE,align="left",limit=W){
 ctx.font="italic 900 "+font+"px Lato,Arial,sans-serif";ctx.textBaseline="middle";ctx.textAlign=align;
 ctx.fillStyle=color;ctx.fillText(s,x,y,limit);
}
function slab(x,y,w,h,c=NAVY){
 ctx.fillStyle=c;ctx.beginPath();ctx.moveTo(x+13,y);ctx.lineTo(x+w,y);ctx.lineTo(x+w-13,y+h);ctx.lineTo(x,y+h);ctx.closePath();ctx.fill();
}
function line(x,y,X,Y,c,width){
 ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(X,Y);ctx.strokeStyle=c;ctx.lineWidth=width;ctx.stroke()
}
function dot(x,y,r,c){ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill()}
function athlete(q,x,y,s,i){
 const down=(t,d)=>[-Math.sin(t)*d*s,Math.cos(t)*d*s], plus=([a,b],[c,d])=>[a+c,b+d];
 const root=[x,y-q[1]*s],hip=plus(root,down(q[2],.2)),top=plus(root,down(q[2],-.2));
 const front=COL[i],back=i?"#af5436":"#237997",edge="#061624";
 ctx.fillStyle="#450f2477";ctx.beginPath();ctx.ellipse(x,y+1,.54*s,.034*s,0,0,Math.PI*2);ctx.fill();
 ctx.lineCap="round";
 function plate(a,b,w,color){
  line(...a,...b,edge,w*s+5);line(...a,...b,color,w*s);
  dot(...a,w*s*.34,edge);dot(...b,w*s*.32,edge)
 }
 for(let j of [6,3]){
  const thigh=q[2]-q[j],shin=thigh-q[j+1],foot=shin-q[j+2],c=j===3?front:back;
  const knee=plus(hip,down(thigh,.45)),heel=plus(knee,down(shin,.5)),toe=plus(heel,down(foot-Math.PI/2,.2));
  plate(hip,knee,.116,c);plate(knee,heel,.11,c);plate(heel,toe,.115,c)
 }
 plate(hip,top,.22,front);
 const face=plus(top,down(q[2],-.083));
 dot(...face,.143*s+3,edge);dot(...face,.143*s,front);
 const v=down(q[2]-Math.PI/2,.1);
 line(...plus(face,v.map(a=>a*(-.5))),...plus(face,v),edge,.099*s);
 dot(...plus(face,v.map(a=>a*.65)),.023*s,GOLD);
 ctx.lineCap="butt";
}
function repeat(img,y,h,offset,width){
 const x=-(offset%width+width)%width;
 for(let a=x;a<W;a+=width)ctx.drawImage(img,a,y,width+.5,h)
}
