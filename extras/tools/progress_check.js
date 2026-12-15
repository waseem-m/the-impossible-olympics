"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs");
const html=fs.readFileSync("progress.html","utf8");
const elements=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(([_,id])=>[id,{value:0,innerHTML:"",textContent:"",setAttribute(k,v){this[k]=v;}}]));
global.document={getElementById:id=>elements[id]};
global.window={addEventListener(){}};
global.location={search:""};
global.fieldView=require("../player/joints.js");
const el=elements,pending=[];
global.requestAnimationFrame=f=>pending.push(f);
el.rate.value=".25";
const preview=process.argv.includes("--quick");
require(require("node:path").resolve(preview?"results/checks/development/test.js":"player/updates.js"));
require("../player/practice.js");
for(const name of ["cat","walk"]){
  el[name].onclick();
  const l=window.PRACTICE[name].steps;
  assert.equal(l.length,preview?2:(name==="cat"?10:11));
  assert.equal(el.practice.max,l.length-1);
  for(const m of ["physical","middle","sensor"]){
    el[m].onclick();
    assert.equal(el[m]["aria-pressed"],"true");el.first.onclick();
    el.time.value=73;el.time.oninput();
    for(let j=0;j<l.length;j++){
      assert.equal(el.time.value,73);assert.equal(el.practice.value,j);
      const s=l[j];
      assert.equal(+s.n,preview?2:24);
      assert.equal(+s.decisions,j*128*2048);
      assert.match(el.updates.textContent,new RegExp("^"+(j*128)+" updates"));
      assert.equal(el.track.innerHTML.includes("FIXED SENSOR"),m==="sensor");
      assert.doesNotMatch(el.chart.innerHTML,/NaN|Infinity|undefined/);
      assert.doesNotMatch(el.track.innerHTML,/NaN|Infinity|undefined/);
      if(j===0){
        assert.equal(+s.up,0);
        assert.deepEqual(s.lanes.high,s.lanes.under);
      }
      const fixed=l[0].lanes.high;
      assert.equal(s.lanes.high.start,fixed.start);
      assert.deepEqual(s.lanes.high.poses.slice(0,fixed.cross+1),fixed.poses.slice(0,fixed.cross+1));
      if(el.more.disabled)assert.equal(j,l.length-1);
      else el.more.onclick();
    }
    el.cross.onclick();
    if(!el.collision.hidden){
      el.collision.onclick();assert.match(el.track.innerHTML,/BAR HIT/);el.lens.onclick();
    }
    el.again.onclick();assert.equal(el.time.value,0);
    el.play.onclick();
    let t=performance.now();
    while(pending.length){
      t+=148;
      pending.splice(0).forEach(f=>f(t));
      assert.doesNotMatch(el.track.innerHTML,/NaN|Infinity|undefined/);
    }
    assert.equal(el.play.textContent,"Replay");
    el.first.onclick();assert.equal(el.practice.value,0);
    el.last.onclick();assert.equal(el.practice.value,l.length-1);
    el.prev.onclick();assert.equal(el.practice.value,l.length-2);
  }
  console.log(name,l.length,"recorded checkpoints in three synchronized comparisons");
}
