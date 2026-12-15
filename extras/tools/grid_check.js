/* Headless checks use the actual exported records. No browser or network needed. */
"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict");
global.window={};
const chart=require("../player/grid.js");
const args=process.argv.slice(2);
require(args[0]?"../"+args[0]:"../player/grid-data.js");
const results=window.GRID;
const draw=(key,h)=>{
  const entry=results.data[key];
  const a=chart.draw(entry,h,false),b=chart.draw(entry,h,true);
  for(const s of [a,b]){
    assert.doesNotMatch(s,/NaN|undefined|Infinity/);
    assert(s.includes(">"+h+" cm<"));
  }
  return [a,b];
};
for(const [key,entry] of Object.entries(results.data)){
  assert.equal(entry.task+"/"+entry.role,key);
  for(const p of entry.points){
    draw(key,p.h);
    assert.equal(p.jumps-p.fixed,p.rescued-p.lost);
    assert(p.jumps<=p.n&&p.rescued<=p.jumps&&p.fixed<=p.n&&p.crossed<=p.n);
    if(p.h===12)assert.equal(p.gain,0);
  }
  console.log(key,entry.points.length,"paired points");
}
if(!results.practice){
  const html=fs.readFileSync("height.html","utf8");
  const el=()=>({value:"",children:[],innerHTML:"",textContent:"",append(x){this.children.push(x)}});
  const parts={};
  for(const m of html.matchAll(/ id="([^"]+)"/g))parts[m[1]]=el();
  global.document={createElement:el,getElementById:k=>parts[k]};
  let chosen;
  const render=chart.mount(results,h=>{chosen=h});
  assert.equal(parts.policy.children.length,4);
  for(const [key,entry] of Object.entries(results.data)){
    render(entry,40);
    parts.policy.value=key;
    parts.policy.onchange();
    for(let h=10;h<=42;h++){
      render(entry,h);
      assert.equal(parts["grid-cm"].textContent,h+" cm");
      assert(parts["actual-reading"].innerHTML.includes(entry.points[h-10].fixed+" of 24 fixed"));
      parts["probe-height"].value=h;
      parts["probe-height"].oninput();
      assert.equal(chosen,h);
      const ch=parts.success;
      ch.getBoundingClientRect=()=>({width:324,left:0});
      ch.onclick({clientX:(57+562*(h-10)/32)/2});
      assert.equal(chosen,h);
    }
  }
}
if(args[1]){
  const key=args[2]||"cat/teach";
  const art=draw(key,40);
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="1296" height="310" viewBox="0 0 1296 310"><rect width="1296" height="310" fill="#0e2443"/>'+art[0]+'<g transform="translate(648)">'+art[1]+'</g></svg>';
  fs.writeFileSync(args[1],svg);
}
