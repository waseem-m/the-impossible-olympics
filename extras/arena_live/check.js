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
function make(){return {options:[],children:[],value:"",append(x){this.children.push(x)},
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
 check(ready);
 check.equal($("events").children.length,7);
 let countRows=0,checks=0;
 for(const k of A.keys){
  $("key").value=k;$("key").onchange();
  for(const button of $("events").children){
   button.onclick();check.equal(event,button.value);
   for(const row of Object.values(A.tapes[k][event])){
    const z=decode(row);
    check.equal(row.key,k);check.equal(row.frames,z.length);
    check.equal(row.policy,A.roster[row.name].sha);
    check(row.error_um<500 && row.trace.length===64);
    check.equal(row.frames,Math.ceil(row.stop*A.fps-1e-9)+1);
    check(Math.abs(z.at(-1).d-row.metres)<.000127);
    check.equal(row.valid,!row.fall&&row.bars.every(r=>r.jump));
    countRows++;
   }
   const names=list();
   for(let j=0;j<names.length;j++){
    const field=[0,1,2].map(i=>names[(j+i)%names.length]);
    setup(event,field);
    for(let u=0;u<=Math.ceil(end*A.fps);u++){
     const [left,s]=camera[u];
     for(let i=0;i<3;i++){
      const x=(sample(i,u/A.fps).d-left)*s;
      check(x>=0&&x<=W,"runner off camera");
      checks++;
     }
    }
    for(const at of [0,3,5,6.6,10,12,15,end])seek(at);
    check.deepEqual(results(lanes),results(lanes.slice().reverse()).reverse());
    check($("verdict").textContent.length>5);
   }
  }
 }
 $("key").value=A.keys[0];$("key").onchange();
 $("special").onclick();check.equal(lanes[1].name,"Spring");check.equal(camera[0][1],40);
 check.equal($("c").options.filter(x=>x.disabled).length,2);
 $("guess").value="Stride";$("guess").onchange();check.equal(receipt().choice,"Stride");
 $("go").onclick();advance(3100);advance(3600);check(Math.abs(t-.5)<.001);
 play();check(!playing);$("finish").onclick();check(playing);advance(6000);check(t===end);
 $("restart").onclick();check.equal(t,0);$("twins").onclick();check.equal(lanes[0].name,"Stride I");
 $("vs").onclick();check.equal(body(lanes[0].name),"cat");
 $("highlight").onclick();check(playing);check.equal(mode,"Replay");seek(0);
 for(const [g,at] of [["earth",1.4],["moon",5.5],["mix",11.3],["leg",7],["hurdles",4.3],["pool",20]]){
  setup(g);seek(at);snap(paint)
 }
 check.deepEqual(results([1,1.0004,1.0006].map((d,i)=>({name:i,valid:i<2,metres:d}))),[0,1]);
 check.deepEqual(results([{valid:false,metres:3}]),[]);
 check.equal(countRows,A.keys.length*88);
 console.log(countRows,"tapes",checks,"projected runner positions, replays, ruling and controls passed");
};
this.movie=(g,field,at)=>{setup(g,field);for(const sec of at){t=Math.min(end,sec);snap(paint)}};
`;
vm.runInNewContext(js+"\n"+tests,env);
setImmediate(()=>{
 if(process.argv[4]){const p=JSON.parse(process.argv[4]);env.movie(...p)}
 else env.run();
 if(process.argv[3])fs.writeFileSync(process.argv[3],JSON.stringify(frames));
});
