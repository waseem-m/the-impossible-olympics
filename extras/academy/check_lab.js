// Node-only replay regression check. Uses a recording canvas for geometry tests.
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const html=fs.readFileSync(process.argv[2],"utf8");
const js=html.split("<script>")[1].split("</script>")[0];
const elements={}, wake=[];
let commands=[],capture=false;
function record(...args){
  for(const n of args) if(typeof n==="number")assert(Number.isFinite(n));
  if(capture)commands.push(args);
}
const pen=new Proxy({},{
  get(obj,key){return (...args)=>record(key,...args.map(a=>typeof a==="object"?a.code:a))},
  set(obj,key,value){record("set",key,value);return true}
});
function create(){
 return {children:[],append(x){this.children.push(x)},add(x){this.children.push(x)},
 click(){this.onclick()},setAttribute(k,v){this[k]=v},getContext(){return pen}};
}
const events={};
const document={documentElement:{dataset:{}},getElementById(id){return elements[id]??=create()},
 createElement:create,addEventListener(k,f){events[k]=f}};
let nextImage=0,loaded;
const window={addEventListener(k,f){assert.equal(k,"load");loaded=f}};
class Image{constructor(){this.code=nextImage++;this.naturalWidth=1640}decode(){return Promise.resolve()}}
const context={document,window,Image,atob,Option:class{},performance:{now:()=>0},cancelAnimationFrame:()=>{wake.length=0},requestAnimationFrame:f=>wake.push(f)};
const test=String.raw`
this.validate=()=>{
 if(!DATA.pilot&&!DATA.preview&&DATA.seed<=3202)throw Error("Check release seed");
 for(const a of [-20,-.1,0,5,20,50])for(const b of [-4,0,.1,20,65]){
   for(const still of [true,false]){
    const {s,origin}=frame([a,b],still);
    for(const x of still?[a,b,-.6,.6]:[a,b])ensure(origin+x*s>=390&&origin+x*s<=1441,"framing");
   }
 }
 for(const [name,r] of Object.entries(DATA.tapes)){
   const d=decode(r),last=d.samples.at(-1);
   ensure(Math.abs(last[0]-d.metres)<.00027,name);
   ensure(r.key===DATA.start&&r.skill===name.split("/")[2],name);
   if(!DATA.pilot&&!DATA.preview&&["stand","recover","up"].includes(r.skill))ensure((r.status==="miss")===Boolean(r.why),name);
   ensure(r.bars.every(b=>!b.jump||(b.hit<0&&b.passed>0&&b.check<=d.stop)),name);
   ensure(r.stop>0&&r.stop<16000&&r.pose&&r.src.length===64&&r.trace.length===64,name);
 }
 for(const n of names)for(const u of DATA.weeks)for(const exam of Object.keys(LESSON)){
  if(exam==="medium")continue;
  preset(n,u,"academy",128,exam);
  for(let a of [0,.3,.65,1]) seek(a*maxTick);
  ensure($("go").textContent==="Replay",n);
 }
 for(const name of ["before","memory","review","skip"]){
  $(name).onclick();ensure(tick===0,name);
 }
 for(const btn of $("tabs").children){
  btn.onclick();ensure(btn["aria-pressed"]===true,btn.id);
 }
 $("pace").value=1;toggle();step(120);ensure(tick===60,"clock");
 toggle();ensure(!playing,"pause");$("reset").onclick();ensure(tick===0,"reset");
 ensure(chosen.every(r=>r.samples.length>1),"empty");
 return Object.keys(DATA.tapes).length;
};
this.shot=(a,w,b,v,exam,t)=>{preset(a,w,b,v,exam);capture();seek(t<0?maxTick:t);finish()};
`;
Object.assign(context,{ensure:assert,step:t=>wake.shift()(t),capture:()=>{commands=[];capture=true},finish:()=>{capture=false}});
vm.runInNewContext(js+test,context);
if(loaded){
 assert.equal(elements.go.disabled,true);
 elements.go.onclick();assert.equal(wake.length,0);
 loaded();
 assert.equal(elements.go.disabled,false);
 for(const [key,expected] of [["1","run"],["2","stand"],["3","stride"],["4","recover"]]){
   events.keydown({key,target:{tagName:"BODY"},preventDefault(){}});
   assert.equal(elements.tabs.children.find(x=>x.id==="tab-"+expected)["aria-pressed"],true);
 }
}
setImmediate(()=>{
 assert.equal(document.documentElement.dataset.ready,"true");
 console.log(context.validate(),"tapes and all coach/checkpoint/task combinations verified");
 if(process.argv[3]){
   const frames=[];
   for(const p of [["direct",128,"academy",128,"race",0],["academy",36,"academy",128,"up",425],
                   ["run-first",128,"direct",128,"race",1200],["academy",4,"revisit",128,"recover",-1]]){
    context.shot(...p);frames.push(commands);
   }
   fs.writeFileSync(process.argv[3],JSON.stringify(frames));
 }
});
