/* Browser-free control checks. The real media audit runs against the files separately. */
"use strict";
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const source=fs.readFileSync("check.html","utf8");
class Part{
  constructor(){this.children=[];this.paused=true;this.disabled=false;this.readyState=2;}
  append(q){this.children.push(q);}
  removeAttribute(){this.src=null;}
  remove(){}
  pause(){this.paused=true;}
  play(){this.paused=false;return Promise.resolve();}
  set currentTime(v){this.at=v;if(this.onseeked)this.onseeked();}
  get currentTime(){return this.at;}
  load(){
    if(!this.src||!this.onloadedmetadata)return;
    if(this.src.includes("gone")){this.onerror();return;}
    this.videoWidth=this.src.includes("bad")?960:1920;
    this.videoHeight=1080;
    this.duration=10.;
    this.onloadedmetadata();
  }
}
class Img{
  set src(value){
    if(!value||value.includes("missing")){this.onerror();return;}
    this.naturalWidth=320;this.naturalHeight=180;this.onload();
  }
}
const ids=Object.fromEntries([...source.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],new Part()]));
const clips=["photo-review","bad","gone","missing","slow"].map(id=>({
    short:id,name:id,seconds:id==="slow"?7:10,mp4:"films/"+id+".mp4",art:id+".jpg",thumb:id+"-small.jpg"}));
const ctx={setTimeout,clearTimeout,Image:Img,window:{PROGRAMME:clips},document:{
    getElementById:k=>ids[k],createElement:()=>new Part()
}};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync("player/ready.js","utf8"),ctx);
(async()=>{
  ids.listen.onclick();assert(!ids.sample.paused);ids.sample.currentTime=5;
  ids.sample.ontimeupdate();assert(ids.sample.paused);
  await ids.run.onclick();
  assert.equal(ids.run.disabled,false);
  assert.equal(ids.meter.value,7);
  assert(ids.status.textContent.startsWith("3 of 7"));
  assert.deepEqual(ids.results.children.map(row=>row.children[0].textContent),
    ["Ready","Check format","Cannot open","Missing image","Check format","Ready","Ready"]);
  for(const row of clips){row.seconds=10;row.mp4="good.mp4";row.art=row.thumb="good.jpg";}
  await ids.run.onclick();
  assert(ids.status.textContent.startsWith("All 7 files"));
  console.log("Sound test controls, failed poster, missing file, dimensions, duration and clean retry passed");
})().catch(error=>{console.error(error);process.exitCode=1;});

