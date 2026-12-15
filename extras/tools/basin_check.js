/* Inspect every swimmer pose, distance, both discounted returns and the page controls. */
"use strict";
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const view=require("../player/lanes.js");
const dir=process.argv[2]||"player/pool";
const sandbox={window:{}};
vm.runInNewContext(fs.readFileSync(path.resolve(dir,"tapes.js"),"utf8"),sandbox);
const data=sandbox.window.POOL;
assert.equal(data.key,81001);assert.equal(data.ticks,1001);assert.equal(data.swimmers.length,data.preview?10:20);
let count=0,renders=0,tests=0;
for(const t of data.swimmers){
  const v=view.unpack(t);
  assert.equal(v.values[0][0],0);
  for(let i=0;i<v.poses.length;i++){
    count++;
    const f=v.poses[i];
    for(let j=0;j<3;j++)assert(Math.abs(Math.hypot(f[j][0]-f[j+1][0],f[j][1]-f[j+1][1])-1)<.0015);
    for(let k=0;k<2;k++){
      const mass=(f[0][k]+2*f[1][k]+2*f[2][k]+f[3][k])/6;
      assert(Math.abs(mass-f[5][k])<=.001001);
      assert(Math.abs(f[4][k]-(f[1][k]*1.5-f[0][k]*.5))<=.00151);
    }
    if(i%2===0){
      assert(Math.abs(f[5][0]-v.values[i/2][0])<.000501);
      assert(Math.abs(f[4][0]-v.poses[0][4][0]-v.values[i/2][1])<.00101);
    }
  }
  for(const k of ["root","body"])for(const g of [".99","1"]){
    const sum=view.series(v.values,k,g);
    const final=v.final.find(d=>d.discount===Number(g));
    assert(Math.abs(sum.at(-1)-final["score_"+k])<.0000001);
    tests++;
  }
}
for(let seed=11011;seed<=11015;seed++)for(const g of data.preview?[.99]:[.99,1]){
  const s=view.prepare(data,seed,g);
  for(const row of s.lanes)for(const p of row.poses)for(const pt of p){
    const x=s.x+pt[0]*s.scale,y=s.y0-268-pt[1]*s.scale;
    assert(x>=295&&x<=1235);
    assert(Math.abs(y)<109);
  }
  for(const k of ["root","body"])for(const mode of ["distance",".99","1"]){
    const z=view.rescored(s,k,mode);
    for(const tick of [0,8,50,99,187,507,994,1000]){
      const scene=view.draw(z,tick);
      assert(!/undefined|NaN|Infinity/.test(scene));
      assert(scene.includes("SEED "+seed)&&scene.includes(k.toUpperCase()));
      renders++;
    }
  }
}
console.log(count,"poses,",tests,"full returns and",renders,"race views");
const html=fs.readFileSync("swim.html","utf8");
class Elem{constructor(){this.value="";this.attrs={};}append(){}setAttribute(k,v){this.attrs[k]=v;}}
const ids=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(a=>[a[1],new Elem()]));
const e={},requests=new Map();
let n=0;
ids.speed.value="1";
vm.runInNewContext(fs.readFileSync("player/basin.js","utf8"),{window:sandbox.window,basin:view,
  location:{pathname:"swim.html",search:""},history:{replaceState(){}},Option:class{},URLSearchParams,
  document:{getElementById:id=>ids[id],addEventListener:(k,f)=>e[k]=f},
  requestAnimationFrame:f=>{requests.set(++n,f);return n;},cancelAnimationFrame:j=>requests.delete(j)});
assert(ids.pool.innerHTML.includes("ROOT DISTANCE"));
ids.one.onclick();assert.equal(ids.seek.value,"50");
ids.body.onclick();assert.equal(ids.seek.value,"50");assert(ids.pool.innerHTML.includes("BODY DISTANCE"));
ids.measure.value=".99";ids.measure.onchange();assert.equal(ids.seek.value,"50");
assert(ids.pool.innerHTML.includes("Scoring γ = 0.99"));
ids.seed.value="11015";ids.seed.onchange();assert(ids.pool.innerHTML.includes("SEED 11015"));
if(!data.preview){ids.learn.value="1";ids.learn.onchange();assert(ids.pool.innerHTML.includes("γ = 1"));}
ids.finish.onclick();assert.equal(ids.seek.value,"1000");
ids.play.onclick();assert.equal(ids.seek.value,"0");
let t=100;
while(requests.size){
  const [idx,f]=Array.from(requests)[0];requests.delete(idx);f(t);t+=122;assert(t<24000);
}
assert.equal(ids.seek.value,"1000");assert(ids.result.innerHTML.includes("Whole-body distance"));
e.keydown({key:"ArrowLeft",target:{matches:()=>false},preventDefault(){}});
assert.equal(ids.seek.value,"999");
console.log("Pausing, training selection, scoring point, time and playback passed");
