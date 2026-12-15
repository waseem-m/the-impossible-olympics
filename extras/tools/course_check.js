"use strict";
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path"),assert=require("node:assert/strict");
const engine=require("../player/seven.js"),practice=process.argv.includes("--practice");
const sub=practice?"player/practice/courses":"player/courses";
const html=fs.readFileSync((practice?"practice-":"")+"course.html","utf8");
const home=path.resolve(sub),book={window:{}};
vm.createContext(book);
const read=file=>vm.runInContext(fs.readFileSync(path.resolve(home,file),"utf8"),book);
read("index.js");
const index=book.window.COURSES;
assert.equal(index.keys.length,practice?3:100);
assert.equal(index.practice,practice);
assert(html.includes(sub+"/index.js"));
for(const part of ["crowd","surface","rail"])assert(fs.statSync(home+"/"+part+".jpg").size>21000);
let tapes=0,frames=0,frozen=0,courses=0,pairs=0;
const clean=s=>assert(!/undefined|NaN|Infinity/.test(s));
for(const k of index.keys){
  for(const task of ["cat","walk"]){
    for(const h of index.levels){
      const id=task+"-"+h+"-"+k;
      read(id+".js");
      const d=book.window.SEVEN[id];
      assert.equal(d.task,task);assert.equal(d.level,h);assert.equal(d.key,k);
      assert.equal(Object.keys(d.clips).length,8);
      const decoded={};courses++;
      for(const [name,r] of Object.entries(d.clips)){
        const lane=decoded[name]=engine.decode(r,task==="cat");
        assert.equal(lane.n,Math.ceil(lane.duration*50-1e-7)+1);
        assert.equal(lane.marks.length,7);
        assert.equal(engine.score(lane,1000),r.jumps);
        assert.equal(lane.poses[0].x,0);
        const loaded=new Set();
        for(const [i,b] of lane.marks.entries()){
          assert(b.cm>=10&&b.cm<=42);
          assert.equal(b.read,lane.constant||b.cm);
          assert(!loaded.has(b.x));
          loaded.add(b.x);
          if(b.jump)assert(b.seen>=0&&b.touch<0&&b.cross>=b.seen&&b.credit>=b.land+10&&b.credit>=b.passed&&b.credit<=1000);
          if(b.touch>=0)assert(!b.clean&&!b.jump);
          if(b.seen>=0&&i>0)assert(b.seen>=lane.marks[i-1].passed);
          assert.equal(engine.decision(b)==="Jump",!!b.jump);
        }
        if(!lane.finish){assert.equal(task,"walk");assert.equal(engine.pose(lane,1000),lane.poses.at(-1));frozen++;}
        frames+=lane.n;tapes++;
      }
      const seen=new Set();
      for(const label of ["race","teach"]){
        const blue=decoded[label];
        for(const alt of ["Fixed","LowCue","Tall","other"]){
          const orange=decoded[alt==="other"?(label==="race"?"teach":"race"):label+alt];
          const lanes=[blue,orange];
          pairs++;
          if(alt!=="other"){
            assert.equal(blue.marks[0].seen,orange.marks[0].seen);
            for(let i=0;i<Math.max(0,blue.marks[0].seen);i++)
              assert.deepEqual(engine.pose(blue,i),engine.pose(orange,i));
          }
          for(const lens of ["race","blue","orange","solo0","solo1"]){
            const cat=task==="cat",camera=engine.follow(lanes,cat,lens),scene={
              data:d,role:label,labels:[label,alt==="other"?(label==="race"?"teach":"race"):label+alt],
              lanes,lens,cat,camera};
            assert.equal(camera.length,1001);
            if(lens==="race"){
              assert.equal(camera[0].left,-7);
              assert.equal(camera[0].span,40);
            }
            let leader=-Infinity;
            for(let i=0;i<=1000;i++){
              const {s,left,span}=camera[i];
              const inspect=lens==="race"?[0,1]:[["blue","solo0"].includes(lens)?0:1];
              for(const j of inspect){
                const a=engine.pose(lanes[j],i),dx=a.x-left;
                assert(dx>1.5&&dx<span-1.5);
                assert(a.top*s<=(lens.startsWith("solo")?435:214.001));
                if(lens==="race"){
                  assert(dx*s>=87.9&&dx*s<=1512.1);
                  leader=Math.max(leader,a.x);
                }
              }
              if(lens==="race"&&leader<18){
                assert(Math.abs(left+7)<1e-8&&span===40);
              }
              if(i>0)assert(Math.abs(left-camera[i-1].left)<.68);
            }
            if(!seen.has(lens)){
              const choices=[0,1000,...blue.marks.flatMap(b=>[b.touch,b.credit,b.seen,b.cross]).filter(i=>i>=0)];
              for(const i of new Set(choices)){
                const art=engine.draw(scene,i);
                clean(art);
                assert(art.includes("START "+k));
              }
              seen.add(lens);
            }
          }
        }
      }
      delete book.window.SEVEN[id];
    }
  }
}
console.log(tapes,"continuous replays in",courses,"course sets,",frames,"poses,",frozen,"falls,",pairs,"pairings with 5 cameras.");
class Element{
  constructor(){this.value="";this.attrs={};this.dataset={};this.children=[];this.hidden=false;}
  append(child){this.children.push(child);}
  getAttribute(k){return this.attrs[k];}
  setAttribute(k,v){this.attrs[k]=v;}
  replaceChildren(){this.children=[];}
  remove(){}
}
const fields=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],new Element()]));
fields.lanes=new Element();
fields.speed.value="1";
const controls={};
let follow=null,issue=null;
const context={
  window:book.window,seven:engine,performance:{now:()=>0},URLSearchParams,Option:class{},
  location:{search:"?task=walk&level=high&key="+index.keys[1],pathname:"/course.html"},history:{replaceState(){}},
  console:{error(e){issue=e;}},requestAnimationFrame(f){follow=f;return 1;},cancelAnimationFrame(){follow=null;},
  document:{querySelector:()=>({src:home+"/index.js"}),getElementById:id=>fields[id],
    addEventListener:(n,f)=>{controls[n]=f;},createElement:()=>new Element(),
    body:{append(tag){read(tag.src);tag.onload();}}}
};
(async()=>{
  vm.createContext(context);vm.runInContext(fs.readFileSync("player/courses.js","utf8"),context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(issue,null);assert.equal(fields.body.value,"walk");
  assert.equal(fields.heat.value,String(index.keys[1]));
  assert.equal(fields.jumps.children.length,21);
  fields.jumps.children[1].onclick();
  assert.equal(fields.camera.value,"solo0");
  assert.equal(+fields.speed.value,.25);
  for(let i=1;follow&&i<1100;i++){const fn=follow;follow=null;fn(i*110);}
  assert.equal(fields.play.textContent,"Play");
  fields.reveal.onclick();
  assert.equal(fields.reveal.attrs["aria-pressed"],"true");
  fields.duel.onclick();
  for(let i=1;follow&&i<260;i++){const fn=follow;follow=null;fn(i*110);}
  assert.equal(fields.play.textContent,"Replay");
  assert.equal(+fields.seek.value,1000);
  fields.body.value="cat";fields.level.value="varied";await fields.body.onchange();
  assert.equal(issue,null);
  fields.other.value="Fixed";fields.runner.value="teach";fields.other.onchange();
  assert(fields.lanes.innerHTML.includes("READS 26"));
  controls.keydown({code:"Digit3",shiftKey:true,target:{tagName:"BODY"},preventDefault(){}});
  assert.equal(fields.camera.value,"solo1");
  fields.back.onclick();
  assert.equal(+fields.seek.value,0);
  fields.draw.onclick();await new Promise(resolve=>setImmediate(resolve));
  assert.notEqual(+fields.heat.value,index.keys[1]);assert.equal(issue,null);
  console.log("Full race, sensor change, random draw, slow motion, results and camera controls passed");
})().catch(err=>{console.error(err);process.exitCode=1;});

