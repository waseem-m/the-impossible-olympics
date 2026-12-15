/* Recompute displayed scores and exercise the entire local recording selection. */
"use strict";
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const engine=require("../player/three.js"),practice=process.argv.includes("--practice");
const html=fs.readFileSync(practice?"practice-late.html":"late.html","utf8"),sub=practice?"player/practice/late":"player/late";
const folder=path.resolve(sub);
assert(html.includes('src="'+sub+'/index.js"'));
const data={window:{}};vm.createContext(data);
const read=name=>vm.runInContext(fs.readFileSync(path.join(folder,name+".js"),"utf8"),data);
read("index");
const d=data.window.LATE;
assert.equal(d.keys.length,practice?2:24);
assert(!d.keys.includes(d.film));
const counts={};
let tapes=0,frames=0,updates=0,scenes=0;
for(const runner of Object.keys(d.actors)){
  for(const k of [...d.keys,d.film]){
    read(runner+"-"+k);
    const raw=data.window.CHANGE_TAPE;
    assert.equal(raw.key,k);
    assert.equal(raw.source,d.actors[runner]);
    assert.equal(Object.keys(raw.clips).length,16);
    tapes++;
    for(const a of [12,40]){
      for(const cm of [...d.levels,-1]){
        const s=engine.change(raw,a,cm);
        assert.equal(s.source,raw.source);
        const lane=s.lanes[1],fixed=s.lanes[a===12?0:2];
        assert.equal(lane.read,a);
        assert.equal(lane.threshold,cm);
        assert.equal(lane.after,cm===-1?a:52-a);
        assert.equal(lane.height,40);
        if(lane.switchAt>=0){
          assert(lane.switchAt>=s.cue);
          assert(lane.actual*100<=cm+1e-7);
          assert(lane.switchTime<=lane.time+lane.switchAt/50+1e-7);
          assert(lane.switchTime>lane.time+(lane.switchAt-1)/50-1e-7);
          updates++;
        }else assert.deepEqual(lane.states,fixed.states);
        if(cm===360)assert.deepEqual(lane.states,s.lanes[a===12?2:0].states);
        if(k!==d.film){
          const id=[runner,a,cm].join("/");
          const row=counts[id]??={jumps:0,contacts:0,gains:0,lost:0,changed:0,response:0};
          row.jumps+=lane.jump;row.contacts+=lane.hit;
          row.gains+=Number(s.delta===1);row.lost+=Number(s.delta===-1);
          row.changed+=Number(lane.switchAt>=0);row.response+=Number(lane.first!==null);
        }
        scenes++;
        for(let i=0;i<s.n;i++){
          frames++;
          const cam=s.camera[i];
          assert(cam.a*cam.s+cam.cx>=275.99&&cam.b*cam.s+cam.cx<=1224.01);
          if(i<lane.switchAt)assert.deepEqual(lane.states[i],fixed.states[i]);
          if(i%12===0||i===lane.switchAt||i===lane.switchAt-1||i===s.n-1||i===s.closest){
            const svg=engine.draw(s,i,k,i===s.n-1);
            assert(!/undefined|NaN|Infinity/.test(svg));
            assert(svg.includes("START "+k)&&svg.includes("ONE SOLID 40 CM HURDLE"));
            if(i===lane.switchAt)assert(svg.includes("READING CHANGED")||i===s.n-1);
            if(i<lane.switchAt)assert(!svg.includes("NEW READING"));
          }
        }
      }
    }
  }
}
assert.equal(d.stats.length,Object.keys(counts).length);
for(const row of d.stats){
  const expected=counts[[row.task,row.initial,row.threshold_cm].join("/")];
  assert(expected);
  for(const [k,v] of Object.entries(expected))assert.equal(v,row[k]);
}
console.log(tapes,"recordings,",scenes,"switch settings,",updates,"updates,",frames,"frames");
class Element {
  constructor(){this.children=[];this.attrs={};this.value="";this.innerHTML="";this.disabled=false;}
  append(c){this.children.push(c);}
  replaceChildren(){this.children=[];}
  setAttribute(k,v){this.attrs[k]=v;}
  remove(){}
}
const $=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],new Element()]));
$.speed.value=".25";$.charts.hidden=true;
const events={};
let next=null;
const context={threeLanes:engine,URLSearchParams,location:{pathname:"/late.html",search:""},history:{replaceState(){}},window:data.window,
  Option:class{},performance:{now:()=>0},requestAnimationFrame(f){next=f;return 1;},cancelAnimationFrame(){next=null;},
  document:{
    getElementById:k=>$[k],querySelector:()=>({src:folder+"/index.js"}),createElement:()=>new Element(),
    addEventListener:(n,cb)=>events[n]=cb,body:{append(tag){vm.runInContext(fs.readFileSync(tag.src,"utf8"),data);tag.onload();}}
  }
};
vm.createContext(context);
vm.runInContext(fs.readFileSync("player/late.js","utf8"),context);
assert.equal($.athlete.value,"cat");
assert.equal(+$.heat.value,81001);
assert.equal($.cells.children.length,8);
assert.equal($.value.textContent,"1.2 m");
$.change.onclick();assert($.race.innerHTML.includes("READING CHANGED"));
$.score.onclick();assert($.race.innerHTML.includes("FINAL RULINGS"));
$.truth.onclick();$.focus.onclick();$.cue.onclick();
$.reveal.onclick();assert(!$.charts.hidden);
$.delay.value="0";$.delay.oninput();assert.equal($.value.textContent,"Never");
assert($.change.disabled);
$.trick.onclick();$.cells.children[0].onclick();
assert.equal($.value.textContent,"3.6 m");
$.athlete.value="walk";$.athlete.onchange();$.heat.value=String(d.keys[0]);$.heat.onchange();
assert.equal($.weights.textContent,d.actors.walk);
assert($.race.innerHTML.includes("START "+d.keys[0]));
$.show.onclick();
for(let k=1;k<220&&next;k++){const f=next;next=null;f(k*80);}
assert.equal($.play.textContent,"Replay");
$.seek.value="7";$.seek.oninput();
events.keydown({target:{tagName:"DIV"},preventDefault(){},code:"ArrowRight"});
assert.equal(Number($.seek.value),8);
console.log("Switch, outcomes, change of runner, playback and keyboard tests passed");

