/* Exercise every recorded quiz, the number keys and the transport controls. */
"use strict";
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const engine=require("../player/three.js"),practice=process.argv.includes("--practice");
const filename=practice?"practice-quiz.html":"challenge.html";
const html=fs.readFileSync(filename,"utf8");
const directory=path.resolve(practice?"player/practice/challenge":"player/challenge");
const data={window:{}};vm.createContext(data);
const read=name=>vm.runInContext(fs.readFileSync(path.join(directory,name+".js"),"utf8"),data);
read("index");
const d=data.window.MATCHES;
assert.equal(d.practice,practice);
assert.equal(d.keys.length,practice?4:100);
let frames=0,clips=0,scenes=0;
const counts={};
for(const k of d.keys){
  read("start-"+k);
  const rows=data.window.HEATS[k];
  assert.equal(Object.keys(rows).length,4);
  for(const [runner,record] of Object.entries(rows)){
    const keys=Object.keys(record.clips);
    assert.equal(keys.length,10);
    const [kind,role]=runner.split("-");
    assert.equal(d.choices[kind][role],record.source);
    counts[runner]??={};
    for(const clip of keys){
      const c=record.clips[clip];
      clips++;
      assert(c.photo!==undefined);
      if(c.photo){
        const h=c.photo;
        assert.equal(h.points.length,kind==="cat"?32:28);
        assert(h.centre[1]>=h.floor&&h.time>=0);
        assert(Math.abs(c.peak-Math.max(0,h.floor*100))<.00051);
        assert(h.points.every(Number.isFinite));
        assert(Math.min(...h.points.filter((_,j)=>j%2===1))>=h.floor);
        assert(h.points.some((v,j)=>j%2===0&&v===h.lowest));
      }else assert.equal(c.peak,0);
      if(c.jump!==null)counts[runner][clip]=(counts[runner][clip]||0)+c.jump;
      if(c.jump===1)assert(c.ok>=0&&c.touch<0&&c.clear===1);
    }
    for(const test of Object.keys(engine.specs)){
      const s=engine.prepare(rows,runner,test);
      assert(s.count>=0&&s.count<=3);
      scenes++;
      const poster=engine.peaks(s,k);
      assert(!/undefined|NaN|Infinity/.test(poster+engine.peakText(s)));
      assert(poster.includes("START "+k)&&poster.includes("PEAK POSES"));
      for(let i=0;i<s.n;i++){
        const cam=s.camera[i];
        assert(cam.s>=22&&cam.s<=126);
        assert(cam.a*cam.s+cam.cx>=275.99&&cam.b*cam.s+cam.cx<=1224.01);
        for(const l of s.lanes){
          assert(l.states[Math.min(i,l.n-1)].head*cam.s<202);
          if(i<s.cue)assert.deepEqual(s.lanes[0].states[i],l.states[i]);
        }
        if(i===0||i===s.closest||i===s.n-1||i%40===0){
          const svg=engine.draw(s,i,k,i===s.n-1);
          assert(!/NaN|undefined|Infinity/.test(svg));
          assert(svg.includes("START "+k));
        }
        frames++;
      }
    }
  }
  if(k!==d.keys[0])delete data.window.HEATS[k];
}
assert.deepEqual(counts,JSON.parse(JSON.stringify(d.counts)));
console.log("Motion and timing checked",clips,"real records,",scenes,"three-lane views,",frames,"frames");
class Stub{
  constructor(){this.dataset={};this.attrs={};this.classList={toggle(){},remove(){}};this.value="";this.disabled=false;}
  append(){} setAttribute(k,v){this.attrs[k]=v} getAttribute(k){return this.attrs[k]} remove(){}
}
const ids=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(a=>[a[1],new Stub()]));
const group=(tag)=>[...html.matchAll(new RegExp('data-'+tag+'="([^"]+)"',"g"))].map(a=>{
  let el=new Stub();el.dataset[tag]=a[1];return el;
});
const votes=group("vote"),tests=group("mode");
assert.equal(votes.length,4);assert.equal(tests.length,4);
const events={},framesQueue=new Map();
let seq=0,err=null;
const context={threeLanes:engine,URLSearchParams,location:{pathname:"/"+filename,search:""},history:{replaceState(){}},window:data.window,
  Option:class{},console:{error(e){err=e},warn(){}},
  requestAnimationFrame(f){framesQueue.set(++seq,f);return seq},cancelAnimationFrame(i){framesQueue.delete(i)},
  document:{
    getElementById:k=>ids[k],querySelectorAll:k=>k==="[data-vote]"?votes:tests,
    querySelector:()=>({src:directory+"/index.js"}),createElement:()=>new Stub(),
    addEventListener:(n,cb)=>events[n]=cb,body:{append(tag){vm.runInContext(fs.readFileSync(tag.src,"utf8"),data);tag.onload();}}
  }
};
ids.speed.value=".25";
vm.runInNewContext(fs.readFileSync("player/challenge.js","utf8"),context);
const flush=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
  await flush(); if(err)throw err;
  assert(ids.race.innerHTML.includes("START "+d.keys[0]));
  votes[2].onclick();assert.equal(votes[2].attrs["aria-pressed"],"true");
  ids.show.onclick();assert(votes.every(v=>v.disabled));
  let t=5000;
  while(framesQueue.size){const [i,f]=[...framesQueue][0];framesQueue.delete(i);f(t);t+=131;assert(t<55000)}
  assert(ids.verdict.innerHTML.includes("of 3"));
  ids.peaks.onclick();
  assert.equal(ids.peaks.attrs["aria-pressed"],"true");
  assert(ids.race.innerHTML.includes("PEAK POSES"));
  events.keydown({key:"p",target:{matches:()=>false},preventDefault(){}});
  assert.equal(ids.peaks.attrs["aria-pressed"],"false");
  assert(!ids.race.innerHTML.includes("PEAK POSES"));
  assert(ids.verdict.innerHTML.includes("of 3"));
  ids.random.onclick();await flush();if(err)throw err;
  assert(Number(ids.heat.value)!==d.keys[0]);
  for(let i=0;i<4;i++){
    tests[i].onclick();await flush();if(err)throw err;
    assert(votes.every(v=>!v.disabled));
    events.keydown({key:"3",target:{matches:()=>false},preventDefault(){}});
    ids.cue.onclick();assert(votes.every(v=>v.disabled));
    ids.peaks.onclick();assert(votes.every(v=>v.disabled));
    assert(ids.race.innerHTML.includes("PEAK POSES"));
    ids.focus.onclick();assert.equal(ids.peaks.attrs["aria-pressed"],"false");
    ids.seek.value=ids.seek.max;ids.seek.oninput();
    assert(ids.verdict.innerHTML.includes("of 3"));
  }
  ids.athlete.value="walk-teach";await ids.athlete.onchange();if(err)throw err;
  assert(ids.race.innerHTML.includes("BIPED"));
  console.log("Start selection, voting, rewind, event changes, scrubbing and rulings passed");
})().catch(e=>{console.error(e);process.exitCode=1});

