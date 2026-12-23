// Exercise the actual packaged script with a recording 2D canvas and virtual clock.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const source=fs.readFileSync(process.argv[2],"utf8");
const js=source.split("<script>")[1].split("</script>")[0];
const frames=[],clock=new Map(),dom={},events={};
let calls=[],recording=false,order=0,next=0;
function add(...args){
 for(const value of args)if(typeof value==="number")assert(Number.isFinite(value));
 if(recording)calls.push(args);
}
const pen=new Proxy({},{
 get(x,k){return (...args)=>add(k,...args.map(a=>typeof a==="object"?a.id:a))},
 set(x,k,v){add("set",k,v);return true}
});
function make(){return {style:{},options:[],children:[],value:"",append(x){this.children.push(x)},
 add(x){this.options.push(x)},replaceChildren(){this.options=[];this.children=[]},
 getContext(){return pen},setAttribute(k,v){this[k]=v}}}
const document={getElementById(id){return dom[id]??=make()},createElement:make,addEventListener(k,h){events[k]=h}};
class Image {constructor(){this.id=order++}decode(){return Promise.resolve()}}
class Option {constructor(text,value){this.text=text;this.value=value}}
const requestAnimationFrame=f=>{clock.set(++next,f);return next};
function advance(t){const f=[...clock.values()];clock.clear();assert.equal(f.length,1);f[0](t)}
const env={document,Option,Image,atob,console,performance:{now:()=>0},advance,requestAnimationFrame,
 cancelAnimationFrame:n=>clock.delete(n),check:assert,
 snap:(draw)=>{recording=true;calls=[];draw();recording=false;frames.push(calls)}};
const tests=String.raw`
this.run=()=>{
 check(loaded);check.equal(D.demos.length,4);$("rate").value="1";
 let tally=0;
 for(let i=0;i<4;i++){
  $("heat").value=i;$("heat").onchange();
  const h=heat();check.equal(h.times.length,21);
  for(const [j,r] of h.times.entries()){
   const tape=load(r);
   check.equal(tape.length,Math.ceil(r.r[2]*.4-1e-7)+1);
   check(Math.abs(r.r[0]-tape.at(-1)[0])<.000127);
   check(r.microns<600&&r.digest.length===64);
   reset();toggle();advance(1000*(r.t-.125));choose();
   check.equal(call,Math.min(j,r.r[8]?j:20));
   for(let step=0;step<22&&playing;step++)advance(1000*(r.t+.125+step));
   check(finished);check.equal($("plot").children.length,21);check(!$("result").hidden);
   check.equal(ownership,call);
   $("actor").onclick();check.equal(call,h.actor);advance(24000);
   $("fixed").onclick();check.equal(call,h.fixed);advance(24000);
   $("plot").children[j].onclick();check.equal(call,j);advance(24000);
   check.equal(ownership,j);
   tally++;
  }
  reset();toggle();advance(10500);check.equal(ownership,20);advance(23000);check(finished);
  reset();toggle();advance(2000);toggle();check(!playing);choose();check.equal(call,3);toggle();advance(23000);check(finished);
 }
 idx=0;reset();snap(paint);toggle();advance(2950);choose();advance(4100);snap(paint);
 advance(6600);snap(paint);advance(24000);snap(paint);
 console.log(tally,"races, legal times, full playback and automatic deadline passed");
}
`;
vm.runInNewContext(js+"\n"+tests,env);
setImmediate(()=>{
 env.run();
 if(process.argv[3])fs.writeFileSync(process.argv[3],JSON.stringify(frames));
});
