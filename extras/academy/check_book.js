// Exercise the report card offline without a browser or external dependencies.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const page=fs.readFileSync(process.argv[2],"utf8"),els={};
for(const [_,id] of page.matchAll(/ id="([a-z0-9-]+)"/gi)){
 assert(!els[id]);els[id]={options:[],style:{},value:"",add(v){this.options.push(v)}}
}
let next;
const check=`
for(const s of ["all",...DATA.seeds]){
  el("cohort").value=s;
  el("cohort").onchange();
  check(picked().length===(s==="all"?DATA.seeds.length:1));
  for(let i=0;i<armNames.length;i++){
    compare(armNames[i],armNames[(i+1)%armNames.length],DATA.skills[(i+3)%DATA.skills.length]);
    for(const id of ["a","b"]){
      const html=el(id).innerHTML;
      check(!html.includes("NaN")&&!html.includes("undefined"));
      check(html.split('data-k=').length===120);
    }
    check(!el("standings").innerHTML.includes("NaN"));
    check(!el("retention").innerHTML.includes("undefined"));
    for(const key of ["spread","motor","ratio"]){
      el("measure").value=key;
      el("period").value=0;el("measure").onchange();
      check(+el("period").value===(key==="spread"?0:1));
      if(key==="spread")check(el("value-first").textContent==="0.500");
      el("period").value=16;el("period").oninput();
      check(el("history").innerHTML.split("<polyline").length===3);
      check(!/NaN|undefined|Infinity/.test(el("history").innerHTML));
      const rows=DATA.training[armNames[i]];
      const actual=picked().map(j=>rows[j][key][16]);
      const v=actual.reduce((a,b)=>a+b,0)/actual.length;
      check(el("value-first").textContent===(key==="spread"?v.toFixed(3):pc(v)));
    }
  }
}
el("restore").onclick();check(el("cohort").value==="all");
el("train-cohort").value=String(DATA.seeds[0]);el("train-cohort").onchange();
check(picked().length===1&&picked()[0]===0);
el("train-left").value="mix";el("train-left").onchange();
check(el("left").value==="mix");
el("restore").onclick();check(el("train-left").value==="academy"&&el("train-cohort").value==="all");
for(const b of ["ref","skip","order"])el(b).onclick();
el("a").onclick({target:{dataset:{k:"4",s:"3"}}});
check(state().age===32&&state().skill==="Vertical jump");
el("play").onclick();check(state().age===0);
for(let j=1;j<=16;j++){run();check(state().age===8*j)}
check(timer===null);
check(el("intervals").innerHTML.split("<tr>").length===5);
check(el("standings").innerHTML.split("<tr>").length===8);
for(const a of armNames){
 const data=DATA.arms[a];
 for(const [i,v] of data.qual.entries()){
   check(0<=v&&v<=DATA.opportunities&&v*3<=data.prefix[i]&&data.prefix[i]<=DATA.opportunities*3);
   check(data.heat[i].at(-1).at(-1)<=v);
 }
}
`;
vm.runInNewContext(page.split("<script>")[1].split("</script>")[0]+check,{
 document:{getElementById:id=>els[id]},Option:class{},check:assert,
 setInterval:f=>{next=f;return 1},clearInterval:()=>{next=null},run:()=>next()});
assert.equal(next,null);console.log("Report card, student filters, retention, exploration and linked selection verified");
