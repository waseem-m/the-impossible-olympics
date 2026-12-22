// Verify every vote, player state and replay digest, plus the geometry at
// known samples. Uses only Node's built-in modules and local case records.
"use strict";
const fs=require("node:fs"), vm=require("node:vm"), crypto=require("node:crypto");
const assert=require("node:assert/strict");
const html=fs.readFileSync(process.argv[2],"utf8");
const anchors=process.argv[3] ? JSON.parse(fs.readFileSync(process.argv[3],"utf8")) : null;
const elements={},pen=new Proxy({}, {get(o,k){return (...xs)=>{
  for(const arg of xs) if(typeof arg==="number")assert(Number.isFinite(arg),k);
}}});
function element(tag="div"){
  return {tagName:tag.toUpperCase(),style:{},children:[],getContext(){return pen},
    replaceChildren(){this.children=[]},setAttribute(k,v){this[k]=v},
    append(x){this.children.push(x)},querySelectorAll(key){return this.children.filter(x=>x.tagName===key.toUpperCase())}}
}
let load,frames=0;
const scope={
  document:{getElementById(id){return elements[id]??=element()},createElement:element,addEventListener(){}},
  window:{addEventListener(name,fn){assert.equal(name,"load");load=fn}},
  performance:{now(){return 0}},Image:class {constructor(){this.naturalWidth=1000}},
  atob,requestAnimationFrame(){return ++frames},cancelAnimationFrame(){},
  verify:assert,anchors,hash:s=>crypto.createHash("sha256").update(Buffer.from(s,"base64")).digest("hex")
};
vm.createContext(scope);
vm.runInContext(html.split("<script>")[1].split("</script>")[0],scope);
load();
const tests=`
verify(ready && DATA.pairs===(DATA.pilot?480:15360));
let refs=0,checks=0;
const answers=[];
for (const [i,c] of DATA.cards.entries()){
  select(i);verify(item===c && !play && tick===0 && !slow);
  const good=[];
  for (const [j,r] of item.lanes.entries()){
    verify(r.q.length===9*(1+r.stop));
    verify(hash(r.poses)===r.trace && r.bars.length===3);
    verify(r.success===Number(r.bars.every(g=>g.jump===1)));
    if(r.success)good.push([r.stop,String(j)]);
    if (anchors){
      const sample=anchors[refs++];
      for (let z=0;z<sample.indices.length;z++){
        const measured=axes(pose(j,sample.indices[z])).flat(2), saved=sample.axes[z].flat(2);
        verify(measured.length===28);
        for(let x=0;x<28;x++){
          verify(Math.abs(measured[x]-saved[x])<1e-12);
          checks++;
        }
      }
    }
  }
  good.sort((a,b)=>a[0]-b[0]);
  const expected=good.length===0?"neither":good.length===2&&good[0][0]===good[1][0]?"shared":good[0][1];
  verify(item.answer===expected);
  answers.push(expected);
  const button=Object.keys(votes).find(b=>votes[b]===expected);
  verify($(button).disabled);
  $(button).onclick();verify(!score.has(i));
  $("go").onclick();
  for(let t=20;play&&t<13000;t+=20)step(t);
  verify(tick===hi && !play && !$(button).disabled);
  $(button).onclick();verify(score.get(i)===expected);
  $("none").onclick();verify(score.get(i)===expected);
  verify(tick===c.focus[0] && slow.i===c.focus[1] && slow.j===c.focus[2]);
  const bars=$("bars").querySelectorAll("button");verify(bars.length===6);
  for(const btn of bars){
    btn.onclick();verify(btn["aria-current"]==="true" && leadIn);
    const mark=tick;
    if(tick<hi){$("forward").onclick();verify(tick===mark+1);$("back").onclick();verify(tick===mark)}
    btn.onclick();toggle();verify(tick===lo && play);
    for(let t=20;play&&t<7500;t+=20)step(t);
    verify(tick===hi && !play);
  }
  $("wide").onclick();verify(!slow && !play && tick===0);
}
verify(score.size===DATA.cards.length);
verify($("mark").textContent.startsWith(String(DATA.cards.length)+" correct"));
$("next").onclick();verify(!score.size && n===0);
if(anchors) verify(refs===anchors.length);
({answers,checks});
`;
console.log(vm.runInContext(tests,scope),"All votes, times, capsule axes and replay digests checked.");
