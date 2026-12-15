/* Exercise the published presentation with both branches and the new eight-event route. */
"use strict";
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const base=path.resolve(process.argv[2]),smoke=process.argv.includes("--smoke");
const here=n=>path.resolve(base,n);
const durations=smoke?{}:JSON.parse(fs.readFileSync(0,"utf8"));
const html=fs.readFileSync(here("index.html"),"utf8");
const scripts=[...html.matchAll(/<script defer src="([^"]+)"/g)].map(k=>k[1]);
assert.deepEqual(scripts,["facts.js","notes.js","events.js","scores.js","lineup.js","booth.js"]);
const dom={},handlers={};
const make=id=>({id,hidden:false,dataset:{},value:0,textContent:"",innerHTML:"",src:"",paused:true,attrs:{},
  addEventListener(type,fn){handlers[id+"."+type]=fn},setAttribute(k,v){this.attrs[k]=v},
  classList:{add(){},remove(){}},removeAttribute(k){this[k]=""},blur(){},replaceChildren(){this.innerHTML=""},
  play(){this.paused=false;return Promise.resolve()},pause(){this.paused=true},
  close(){this.open=false;handlers["drawer.close"]()},showModal(){this.open=true}});
const el=id=>dom[id]||(dom[id]=make(id));
for(const id of ["studio","movie","viewport","drawer","toggle","alert","hud","position","progress","sound","chapter"]){
  assert(html.includes('id="'+id+'"'));el(id);
}
global.window={addEventListener:(k,f)=>{handlers["."+k]=f}};
global.document={getElementById:el,querySelectorAll:()=>[],querySelector:()=>make("option")};
global.HTMLButtonElement=class{};
global.clearTimeout=()=>{};global.setTimeout=()=>1;
for(const src of scripts)require(here(src));
const {order,cup,field,events,pages,elapsed,seconds}=window.RACE;
assert.equal(window.SPECIAL.samples,smoke?2:100);
assert.equal(order.length,22);
assert.equal(field.length,9);
for(const code of ["finish","fieldTable"]){
  const view=pages[code]();
  assert(view.includes("Fixed 40"));
  for(const t of ["cat","walk"]){
    assert.equal(window.SPECIAL.race[t].length,3);
    for(const v of window.SPECIAL.race[t])assert(view.includes(">"+v.toFixed(2)+"<"));
  }
}
const summary=pages.fieldTable();
assert(summary.includes("Shared"));
for(const event of ["moon","ice","leg","mix"]){
  const runners=window.SPECIAL.run[event];
  assert.equal(runners.length,3);
  const cells=runners.map(r=>"<td>"+Math.round(window.SPECIAL.samples*r[0])+"</td>").join("");
  assert(summary.includes(cells),event);
}
assert.equal(cup.length,7);
assert(elapsed<=876&&elapsed>=840,elapsed);
assert.equal(order.at(-2),"heightTest");
assert(!order.includes("stride")&&!order.includes("loophole"));
assert.equal(field.at(-1),"fieldTable");
const current=()=>dom.viewport.attrs["data-current"];
const key=k=>handlers[".keydown"]({key:k,preventDefault(){}});
const click=data=>handlers["studio.click"]({target:{closest:()=>({blur(){},dataset:data})}});
const act=action=>click({action});
const checkPage=id=>{
  assert.equal(current(),id);
  if(events[id].movie){
    const video=dom.movie;
    assert(!video.hidden&&dom.viewport.hidden);
    assert(video.src.endsWith("/"+window.RACE.branch(events[id].movie)+".mp4"));
    assert(!video.paused);
    key(" ");assert(video.paused);key(" ");assert(!video.paused);
  }else{
    assert(dom.movie.hidden&&!dom.viewport.hidden);
    assert(!/undefined|NaN|Infinity/.test(dom.viewport.innerHTML),id);
    assert(dom.viewport.innerHTML.length>=230);
  }
};
checkPage("start");
assert(dom.viewport.innerHTML.includes('data-action="field"'));
const actual={};
const routes=[["show",1,order],["show",2,order],["cup",2,cup],["field",0,field]];
for(const [action,variant,route] of routes){
  act(action);
  for(const id of route){
    checkPage(id);
    if(id==="vote"){
      key("ArrowRight");assert.equal(current(),"vote");
      key(String(variant));
    }
    if(id==="finale")assert(dom.movie.src.endsWith(variant===2?"/reverse.mp4":"/medley.mp4"));
    if(id==="body")assert(dom.viewport.innerHTML.includes("Match the practice"));
    if(id==="repeat")assert(dom.viewport.innerHTML.includes("Try the hurdles"));
    if(id==="practice"){el("jump").onclick();assert(+el("moment").value>0);}
    if(id==="fieldTable"||id==="finish")assert(dom.viewport.innerHTML.includes("Specialist report"));
    key("n");assert(dom.drawer.open&&dom.drawer.innerHTML.length>200);key("n");
    key("ArrowRight");
  }
  checkPage("start");
}
for(const [name,title] of window.SPECIAL.options){
  key("c");assert(dom.drawer.innerHTML.includes(title),title);
  click({go:"demo-"+name});checkPage("demo-"+name);key("Home");checkPage("start");
}
key("c");assert(dom.drawer.innerHTML.includes("Truth or twelve?"));
click({go:"field-pool"});checkPage("field-pool");key("ArrowRight");checkPage("field-earth");
key("ArrowLeft");assert(dom.movie.paused);key(" ");checkPage("field-pool");key("ArrowLeft");checkPage("start");
key("Enter");checkPage("growth");key("Home");
// Write the run sheet before checking its link from the title screen.
const notes=window.NOTES;
let guide="# The Impossible Olympics\n\nOpen "+'`classroom/index.html`'+". Press F for full screen and Enter to start. Press Right after each section, including films. Left returns. N shows notes on the same screen. C opens all chapters. M mutes. Press Home to return to the opening. In the Medley vote press 1 or 2 before advancing.\n\n";
guide+="The main route takes "+notes.finish[0].split("–").at(-1)+". Speak over the films and keep the remaining time for a question. The Cup is a short audience competition. Specialists plays eight optional films, followed by a comparison table. Both the original report and the separate specialist report are included. Every number comes from the corresponding study.\n\n";
for(const id of order){
  const [slot,words,hint]=notes[id];
  guide+="## "+slot+" · "+events[id].title+"\n\n"+words+"\n\n";
  if(hint)guide+="*"+hint+"*\n\n";
}
guide+="## Optional events\n\n";
for(const id of [...field,...Object.keys(events).filter(x=>x.startsWith("demo-"))]){
  guide+="**"+events[id].title+"**  "+notes[id][1]+"\n\n";
}
guide+="The two running comparisons have different protocols. The 12.8-second study pairs independent training runs. The extra events use 20-second development policies. The height movie measures two filmed checkpoints. The last table uses the high-course racers. These are different questions. See `Specialist_Events.pdf` and `report/Impossible_Olympics.pdf` for definitions and limitations. The source and credits accompany the separate packages.\n";
const sheet=here("../SHOW.md");
if(!fs.existsSync(sheet))fs.writeFileSync(sheet,guide);else assert.equal(fs.readFileSync(sheet,"utf8"),guide);
for(const [id,e] of Object.entries(events)){
  if(!e.movie){
    const html=pages[id]();
    assert(!/undefined|NaN|Infinity/.test(html),id);
    for(const m of html.matchAll(/(?:href|src)="([^"]+)"/g)){
      assert(!m[1].includes("://"),m[1]);
      if(!smoke)assert(fs.existsSync(here(m[1])),m[1]);
    }
  }else if(e.movie!=="branch"){
    const src=here("../stadium/video/"+e.movie+".mp4");
    if(!smoke){
      assert(fs.statSync(src).size>0,src);
      const duration=durations[e.movie];
      assert(Number.isFinite(duration),e.movie);
      assert(duration>1);actual[id]=duration;
      if(order.includes(id))assert(duration<seconds[id]+.04,id+" exceeds speaking slot");
    }
  }
}
if(!smoke){
  assert(Math.max(actual.medley,actual.reverse)<=seconds.finale+.04);
  assert(Math.abs(actual.heightTest-90)<.04);
}
console.log("Combined routes validated.",order.length,"main chapters,",elapsed,"seconds,",Object.keys(events).length,"available,",smoke?"rendering smoke check":Object.keys(actual).length+" movies.");

