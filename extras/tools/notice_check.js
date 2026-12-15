"use strict";
const check=require("node:assert/strict"),test=require("../player/notice.js"),path=require("node:path");
global.window={};
const dir=process.argv.includes("--practice")?"player/practice/worlds":"player/worlds";
require(path.resolve(dir,"races.js"));
let n=0,nFrames=0;
for(const name of ["moon","ice","leg","mix"])for(const delay of [-2,0,2]){
  const s=test.scene(window.NOTICE,name,delay);
  const [a,b,c]=s.lanes;
  const onset=5+delay,back=(name==="mix"?15:12)+delay;
  check.equal(s.key,81001);
  check.equal(s.plan[1][0],onset);check.equal(s.plan.at(-1)[0],back);
  check.equal(test.at(s,50*onset-1).world,0);
  check.equal(test.at(s,50*onset-100).to,s.plan[1][1]);
  check.equal(test.at(s,50*onset-101).to,-1);
  check.notEqual(test.at(s,50*back-1).world,0);
  check.equal(test.at(s,50*back).world,0);
  for(let i=0;i<=1000;i++){
    const camera=s.cam[i];
    if(i<=50*(onset-2)){check.deepEqual(a.poses[i],b.poses[i]);check.equal(a.x[i],b.x[i]);}
    if(i<=50*onset){check.deepEqual(b.poses[i],c.poses[i]);check.equal(b.x[i],c.x[i]);}
    for(const l of s.lanes){
      if(i/50>=l.stop){
        check(Math.abs(l.x[i]-l.metres)<.00051);
        check.deepEqual(l.poses[i],l.poses.at(-1));
      }
      for(const segment of l.poses[i])for(const [dx,z] of segment){
        const x=751+camera.scale*(l.x[i]-camera.mid+dx);
        check(x>260&&x<1250,"Runner at edge "+x);
        check(Number.isFinite(z)&&z>-.5&&z<2.4,"Invalid capsule");
      }
    }
    for(const flag of [false,true]){
      const svg=test.draw(s,i,flag);
      check(!/NaN|Infinity|undefined/.test(svg));
      check(svg.includes(test.at(s,i).t.toFixed(2)+" s"));
      nFrames++;
    }
  }
  n++;
}
console.log(n,"schedule comparisons,",nFrames,"SVG frames, every pose and final distance checked");

const fs=require("node:fs"),vm=require("node:vm");
const html=fs.readFileSync("weather.html","utf8");
class Element {
  constructor(){this.style={};this.attrs={};this.value="";}
  setAttribute(k,v){this.attrs[k]=v;}
}
const byId=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],new Element()]));
byId.recordings.src="./"+dir+"/races.js";byId.speed.value="1";
const listeners={},tickets=new Map();
let serial=0;
vm.runInNewContext(fs.readFileSync("player/weather.js","utf8"),{
  notices:test,window,document:{getElementById:id=>byId[id],addEventListener:(k,f)=>listeners[k]=f},
  requestAnimationFrame:f=>{tickets.set(++serial,f);return serial;},cancelAnimationFrame:k=>tickets.delete(k),
  Image:class{},URLSearchParams,location:{pathname:"weather.html",search:"?event=ice&offset=-2"},
  history:{replaceState(){}}
});
check.equal(byId.event.value,"ice");
check.equal(byId.advance.value,"-2");
for(const ev of ["moon","ice","leg","mix"])for(const off of [-2,0,2]){
  byId.event.value=ev;byId.event.onchange();
  byId.advance.value=String(off);byId.advance.onchange();
  byId.notice.onclick();check.equal(+byId.seek.value,(3+off)*50);
  byId.before.onclick();check.equal(+byId.seek.value,(5+off)*50-2);
  byId.switch.onclick();check.equal(+byId.seek.value,(5+off)*50);
  check(byId.world.innerHTML.includes(test.names[ev==="mix"?1:["","moon","ice","leg"].indexOf(ev)]));
  byId.individual.onclick();check(byId.world.innerHTML.includes("TORSO VIEW"));
  byId.restore.onclick();check.equal(+byId.seek.value,((ev==="mix"?15:12)+off)*50);
  byId.after.onclick();check.equal(+byId.seek.value,((ev==="mix"?17:14)+off)*50);
  byId.shared.onclick();check(byId.world.innerHTML.includes("SHARED SCALE"));
  byId.finish.onclick();check.equal(byId.seek.value,"1000");
  byId.play.onclick();check.equal(byId.seek.value,"0");
  check.equal(tickets.size,1);
  for(let v of [1234,1334,1534]){
    const fn=tickets.get(serial);tickets.delete(serial);fn(v);
  }
  byId.play.onclick();check.equal(tickets.size,0);check.equal(byId.seek.value,"15");
}
console.log("All four events, time changes, camera controls, bookmarks, animation and replay passed");

