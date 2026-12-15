/* Exercise the actual film chooser, URL fragments and keyboard controls offline. */
"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict");
const html=fs.readFileSync("START_HERE.html","utf8");
const elements={};
function add(tag){
  const z={tagName:tag.toUpperCase(),children:[],offsetTop:0,offsetHeight:20,clientHeight:160,scrollTop:0,
    paused:true,hidden:false,attrs:{},append(child){child.parentElement=z;child.offsetTop=z.children.length*50;z.children.push(child);},
    setAttribute(k,v){z.attrs[k]=v;},pause(){z.paused=true;},load(){z.currentTime=0;},play(){z.paused=false;z.onplay();}};
  return z;
}
for(const m of html.matchAll(/<([a-z0-9]+)[^>]*\bid="([a-z-]+)"/g))elements[m[2]]=add(m[1]);
elements["result-label"].parentElement=add("div");
global.document={getElementById:k=>elements[k],createElement:add};
const events={};
global.innerWidth=1920;
global.window={addEventListener(k,f){events[k]=f;}};
global.location={hash:"#shorter-bar"};
global.history={replaceState(_,__,where){location.hash=where;}};
require("../player/programme.js");require("../player/program.js");
const list=elements.list.children.filter(m=>m.tagName==="BUTTON");
assert.equal(window.PROGRAMME.length,list.length);
assert(window.PROGRAMME.length>=8);
assert.equal(elements.film.src,"films/shorter-bar.mp4");
const key=code=>events.keydown({code,target:add("body"),preventDefault(){}});
for(let i=0;i<list.length;i++){
  list[i].onclick();
  const item=window.PROGRAMME[i];
  assert.equal(location.hash,"#"+item.name);
  assert.equal(elements.film.src,item.mp4);
  assert.equal(elements.title.textContent,item.title);
  assert.equal(list.filter(z=>z.attrs["aria-pressed"]==="true").length,1);
  assert.equal(elements.data.href,item.details);
  for(const f of [item.art,item.thumb,item.mp4,item.details])assert(fs.statSync(f).size>0);
  assert(elements.answer.hidden && !elements.begin.hidden);
  elements.reveal.onclick();
  assert(!elements.answer.hidden && elements.result.textContent.length>40);
  assert.equal(elements.reveal.attrs["aria-expanded"],"true");
  elements.begin.onclick();
  assert(!elements.film.paused && elements.begin.hidden);
  key("Space");
  assert(elements.film.paused);
  key("ArrowRight");
  assert.equal(elements.film.src,window.PROGRAMME[(i+1)%list.length].mp4);
  key("ArrowLeft");
  assert.equal(elements.film.src,item.mp4);
}
elements.next.onclick();
assert.equal(elements.film.src,window.PROGRAMME[0].mp4);
console.log("Offline controls and files verified for",list.length,"films.");
