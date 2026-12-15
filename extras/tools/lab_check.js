/* Exercise the real UI code in Node without a browser or external packages. */
"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs");
const tour=process.argv.includes("--tour");
const asset=name=>require(require("node:path").resolve("player",name+".js"));
const html=fs.readFileSync("height.html","utf8"), els={};
function node(){
  return {value:"",textContent:"",innerHTML:"",children:[],events:{},classList:{toggle(){}},
          style:{},focus(){if(this.onfocus)this.onfocus();},scrollIntoView(){},remove(){},
          append(el){this.children.push(el);},replaceChildren(){this.children=[];},
          addEventListener(k,f){this.events[k]=f;},setAttribute(k,v){this[k]=v;}};
}
for(const m of html.matchAll(/ id="([^"]+)"/g))els[m[1]]=node();
const presets=[...html.matchAll(/data-cm="(\d+)"/g)].map(m=>({...node(),dataset:{cm:m[1]}}));
const starts=[...html.matchAll(/<option value="((?:cat|walk|place)-[a-z0-9-]+)"/g)].map(m=>m[1]);
assert(starts.length>0);
global.window=node();
global.location={search:""};
global.document={getElementById:id=>els[id],createElement:node,querySelectorAll:()=>presets,querySelector:node};
let pending=[];
global.requestAnimationFrame=f=>pending.push(f);
for(const model of starts)asset("lab/"+model);
if(!tour){
  asset("placements");
  global.placementMap=asset("placement-map");
}
asset("means");
global.firstCommand=require("../player/first-command.js");
global.fieldView=require("../player/joints.js");
els.start.value=starts[0];els.rate.value=".25";els.height.value="40";
asset("height");
for(const model of starts){
  const db=window.TRACKS[model];
  els.start.value=model;els.start.onchange();
  assert.equal(els.verdict.children.length,33);
  assert.equal(els.command.hidden,false);
  els["command-height"].value="32";
  els["command-height"].oninput();
  assert.equal(els.reading.textContent,"32 cm");
  els["watch-command"].onclick();
  assert.equal(els.time.value,12);
  const atCue=els.track.innerHTML;
  const recorded=els["command-table"].innerHTML;
  els.sample.onclick();
  assert.match(els["draw-number"].textContent,/Draw 1 of 32/);
  assert.notEqual(els["command-table"].innerHTML,recorded);
  assert.equal(els.track.innerHTML,atCue);
  els.greedy.onclick();
  assert.equal(els["command-table"].innerHTML,recorded);
  assert.equal(els.track.innerHTML,atCue);
  assert.equal(new Set(db.clips.flatMap(r=>r.lanes.map(l=>l.start))).size,1);
  els.time.value=43;els.time.oninput();
  els.pin.onclick();assert.equal(els.pin["aria-pressed"],"true");
  for(const b of [...presets,...els.verdict.children,els.physical,els.sensor]){
    b.onclick();
    assert.equal(els.time.value,43);
  }
  els.height.value=12;els.height.oninput();assert.equal(els.time.value,43);
  els.play.onclick();els.play.onclick();els.play.onclick();
  const now=performance.now()+120;
  pending.splice(0).forEach(f=>f(now));
  assert.equal(pending.length,1);
  assert.ok(els.time.value>43);
  els.pin.onclick();assert.equal(els.pin["aria-pressed"],"false");
  pending.splice(0).forEach(f=>f(now+20));
  assert.equal(pending.length,0);
  for(const mode of ["sensor","physical"]){
  els[mode].onclick();
  assert.equal(els[mode]["aria-pressed"],"true");
  let total=0;
  for(let h=10;h<=42;h++){
    const clip=db.clips[h-10];
    const [a,b]=fieldView.compare(db,h,mode==="physical").lanes;
    assert.strictEqual(a,clip.lanes[0]);
    assert.strictEqual(b,mode==="physical"?db.clips[2].lanes[0]:clip.lanes[1]);
    if(h===12)assert.deepEqual(a,b);
    assert.deepEqual(a.poses.slice(0,a.cue+1),b.poses.slice(0,a.cue+1));
    assert.equal(a.cue,12);
    for(const lane of clip.lanes){
      assert(lane.poses.every(p=>p.length===(db.task==="cat"?32:28)&&p.every(Number.isSafeInteger)));
      assert.equal(lane.poses.length,lane.z.length);
      assert(lane.landed===undefined);
      if(lane.jump){
        assert(!lane.hit&&lane.clean&&lane.flight>=.08);
        assert(lane.land>0&&lane.impact<0&&lane.passed>0);
      }
    }
    els.height.value=h;els.height.oninput();
    assert.equal(els.reading.textContent,h+" cm");
    assert.match(els.track.innerHTML,new RegExp("BAR   "+(mode==="physical"?12:h)+" CM"));
    assert.match(els.track.innerHTML,new RegExp("BAR   "+h+" CM"));
    assert.equal(els.track.innerHTML.includes("FIXED SENSOR"),mode==="sensor");
    if(Math.max(a.cross,a.land,a.impact,b.cross,b.land,b.impact)>320)console.log("Off-window event",model,h);
    for(let j=0;j<els.time.max;j+=11){
      els.time.value=j;els.time.oninput();
      assert.doesNotMatch(els.track.innerHTML,/NaN|undefined|Infinity/);
    }
    els.cross.onclick();
    els.lens.onclick();
    assert.equal(els.lens["aria-pressed"],"true");
    assert.match(els.track.innerHTML,/FOOT CAMERA/);
    assert.doesNotMatch(els.track.innerHTML,/NaN|undefined|Infinity/);
    els.lens.onclick();
    assert.equal(els.lens["aria-pressed"],"false");
    assert.doesNotMatch(els.track.innerHTML,/FOOT CAMERA/);
    const hit=Math.min(...[a,b].map(r=>r.impact>=0?r.impact:Infinity));
    assert.equal(els.impact.hidden,hit>els.time.max);
    if(!els.impact.hidden){
      els.impact.onclick();
      assert.equal(els.time.value,hit);
      assert.match(els.track.innerHTML,/BAR HIT/);
      els.lens.onclick();
    }
    els.again.onclick();assert.equal(els.time.value,0);
    els.play.onclick();
    let t=performance.now();
    while(pending.length){
      const callbacks=pending;pending=[];
      t+=135;
      callbacks.forEach(f=>f(t));
    }
    assert.equal(els.play.textContent,"Replay");
    assert.equal(els.time.value,els.time.max);
    total+=a.jump;
  }
  presets[0].onclick();assert.equal(els.reading.textContent,"12 cm");
  els.verdict.children[32].onclick();assert.equal(els.reading.textContent,"42 cm");
  console.log(model,mode,"verified 33 complete slider positions and replays. Correct-reading jumps",total);
  }
}

if(!tour){
// Local script loading and navigation on the same clock as the height slider.
const scripts=[];
document.head={append(node){scripts.push(node);}};
function settle(i=0){
  const script=scripts.splice(i,1)[0];
  assert.match(script.src,/^player\/lab\/place-(cat|biped|seven)-\d+-\d+.js$/);
  require("../"+script.src);
  script.onload();
}
els.start.value="cat-gauge-81001";els.start.onchange();
els.runup.value="8";els.runup.onchange();
els.runup.value="8.5";els.runup.onchange();
assert.equal(scripts.length,2);
settle(1);settle();
assert.equal(els.runup.value,"8.5");
assert.match(els.source.textContent,/at 8.5 m/);
assert.equal(els["work-area"].inert,false);
els.runup.value="11";els.runup.onchange();
scripts.pop().onerror();
assert.match(els["load-note"].textContent,/could not/);
assert.equal(els.runup.value,"8.5");
for(const obj of Object.values(window.PLACEMENTS)){
  const init=obj.places.find(x=>x.x===obj.normal);
  els.start.value=init.tag;els.start.onchange();
  assert.equal(els.positions.hidden,false);
  assert.equal(els.runup.children.length,9);
  assert.equal(els.runup.value,String(init.x));
  for(const place of obj.places){
    els.runup.value=String(place.x);els.runup.onchange();
    if(scripts.length)settle();
    const db=window.TRACKS[place.tag];
    assert.equal(db.key,obj.key);
    assert.equal(db.source,obj.source);
    assert.equal(db.bar,place.x);
    assert.equal(db.clips.length,33);
    assert.ok(els.source.textContent.includes("at "+place.x+" m"));
    for(const mode of ["physical","sensor"]){
      els[mode].onclick();
      const cells=els["move-map"].children.filter(el=>el.onclick);
      assert.equal(cells.length,9*33);
      assert.equal(els["position-counts"].children[0].children[0].children.length,9);
      cells[0].onkeydown({key:"ArrowDown",preventDefault(){}});
      assert.equal(cells[33].tabIndex,0);
      for(let i=0;i<33;i++){
        const c=cells[obj.places.indexOf(place)*33+i];
        c.onclick();
        const r=db.clips[i];
        assert.equal(els.reading.textContent,(i+10)+" cm");
        assert.equal(c["aria-pressed"],"true");
        assert(!/NaN|undefined|Infinity/.test(els.track.innerHTML));
        assert.equal(r.cm,i+10);
        const outcome=a=>a.jump?"J":a.hit?"H":"O";
        assert.equal(outcome(r.lanes[0]),place.true[i]);
        assert.equal(outcome(r.lanes[1]),place.low[i]);
        if(i===2)assert.deepEqual(...r.lanes);
        const [x,y]=r.lanes;
        assert.equal(x.cue,12);
        assert.equal(x.start,y.start);
        assert.deepEqual(x.poses.slice(0,13),y.poses.slice(0,13));
        const conditional=mode==="physical"?db.clips[2].lanes[0]:y;
        assert.equal(c.title.includes("Orange verified jump"),!!conditional.jump);
        assert(!els["work-area"].inert);
        els.lens.onclick();
        assert(!/NaN|undefined|Infinity/.test(els.track.innerHTML));
        els.lens.onclick();
      }
    }
  }
  console.log("Verified 297 height and position pairs using both comparisons for",obj.source);
}
els.start.value="walk-slope-81001";els.start.onchange();
assert.equal(els.positions.hidden,true);
assert.equal(els["run-picker"].hidden,true);
assert.equal(scripts.length,0);
}

// Test both foot capsule endpoints, including radii. A valid SVG alone
// cannot detect the high-jumping athlete disappearing above the crop.
let pairedFrames=0;
for(const db of Object.values(window.TRACKS)){
  const feet=db.task==="cat"?[4,7]:[3,6], r=db.task==="cat"?.046:.06;
  for(let h=10;h<=42;h++)for(const physical of [true,false]){
    const c=fieldView.compare(db,h,physical);
    const n=Math.max(...c.lanes.map(l=>l.poses.length));
    for(let i=0;i<n;i++){
      const view=fieldView.footView(db,c,i);
      const {scale,centre,drop}=view;
      for(const lane of c.lanes){
        const pose=lane.poses[Math.min(i,lane.poses.length-1)];
        for(const j of feet)for(let k=4*j;k<=4*j+2;k+=2){
          const x=752+(pose[k]/1000-centre)*scale,y=267-drop-pose[k+1]/1000*scale;
          assert.ok(x-r*scale>=290&&x+r*scale<=1206&&y-r*scale>=0&&y+r*scale<=267);
        }
      }
      pairedFrames++;
    }
  }
}
const film=window.TRACKS["walk-shuffled-81001"];
if(film){
  assert.equal(film.clips[31].cm,41);
  assert(film.clips[31].lanes.every(l=>l.jump));
  assert(film.clips[32].lanes[0].jump&&film.clips[32].lanes[1].hit);
}
console.log("Foot camera kept both athletes’ feet visible in",pairedFrames,"paired frames.");
let outputs=0;
for(const record of Object.values(window.MEANS.tracks)){
  assert.equal(record.mu.length,33);
  assert.equal(record.sd.length,6);
  for(let h=10;h<=42;h++){
    for(const noise of [null,...window.MEANS.z]){
      const rows=firstCommand.commands(record,h,noise);
      assert.equal(rows.length,6);
      for(const [i,r] of rows.entries()){
        const expected=noise?record.sd[i]*noise[i]:0;
        const raw=[record.mu[h-10][i]+expected,record.mu[2][i]+expected];
        assert.deepEqual(raw,r.raw);
        for(const k of [0,1]){
          const z=raw[k];
          assert.equal(r.cmd[k],z<-1?-1:z>1?1:z);
        }
        if(h===12)assert.equal(r.cmd[0],r.cmd[1]);
      }
      outputs+=rows.length;
    }
  }
}
console.log("Checked",outputs,"paired motor outputs with clipping. Playback unchanged.");

