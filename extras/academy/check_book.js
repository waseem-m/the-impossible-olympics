// Exercise the report card offline without a browser or external dependencies.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const page=fs.readFileSync(process.argv[2],"utf8"),els={};
for(const [_,id] of page.matchAll(/ id="([a-z0-9-]+)"/gi)){
 assert(!els[id]);els[id]={options:[],value:"",add(v){this.options.push(v)}}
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
  }
}
el("restore").onclick();check(el("cohort").value==="all");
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
assert.equal(next,null);console.log("Report card, student filters, memory tests and linked selection verified");
