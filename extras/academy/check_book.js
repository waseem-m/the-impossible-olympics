// Exercise the report card offline without a browser or external dependencies.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const page=fs.readFileSync(process.argv[2],"utf8"),els={};
// The optional study table has plain numeric fields and short coach IDs.
const paired=[];
if(process.argv[3]){
 const [head,...lines]=fs.readFileSync(process.argv[3],"utf8").trimEnd().split(/\r?\n/);
 const fields=head.split(",");
 for(const line of lines){
  const cells=line.split(",");
  assert.equal(cells.length,fields.length);
  paired.push(Object.fromEntries(fields.map((k,j)=>[k,cells[j]])));
 }
}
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
    check(!/NaN|undefined|Infinity/.test(el("arrivals").innerHTML));
    for(const t of [0,4000,6000]){
      el("cursor").value=t;el("cursor").oninput();
      for(const [j,id] of ids.entries()){
        const arm=one(id),ticks=picked().flatMap(seed=>arm.finish[seed]);
        const count=ticks.filter(k=>k>0&&k<=t).length;
        check(el(j?"by-second":"by-first").textContent===num(count));
        if(t===6000)check(count===sum(picked().map(k=>arm.qual[k])));
      }
    }
    el("eight").onclick();check(+el("cursor").value===4000);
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
el("race-right").value="mix";el("race-right").onchange();
check(el("train-right").value==="mix"&&el("right").value==="mix");
el("race-cohort").value="all";el("race-cohort").onchange();
check(picked().length===DATA.seeds.length);
const sample=raceStats([50,1000,0,200,2400,3000,0],[100,900,0,200,0,0,1]);
check(sample.wins[0]===3&&sample.wins[1]===2&&sample.both===3&&sample.out===1&&sample.ties===1);
check(Math.abs(sample.mean-1/30)<1e-9);
check(raceStats([0,120],[120,0]).mean===null);
if(paired.length){
 check(paired.length===DATA.seeds.length*armNames.length*(armNames.length-1));
 const checked=new Set();
 for(const row of paired){
  const i=DATA.seeds.indexOf(+row.seed);
  const key=[i,row.arm,row.opponent].join("/");
  check(i>=0&&row.arm!==row.opponent&&!checked.has(key));
  checked.add(key);
  const m=raceStats(DATA.arms[row.arm].finish[i],DATA.arms[row.opponent].finish[i]);
  check(m.wins[0]===+row.win&&m.wins[1]===+row.loss&&m.out===+row.both_out);
  check(m.ties===+row.tie&&m.both===+row.both_valid);
  check(m.both?Math.abs(m.mean-Number(row.time_delta_s))<1e-7:row.time_delta_s==="");
 }
}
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
   const c=data.cleared[i],times=data.finish[i];
   check(c.length===3&&c[0]<=DATA.opportunities&&c[0]>=c[1]&&c[1]>=c[2]&&c[2]>=v);
   check(sum(c)===data.prefix[i]&&times.filter(Boolean).length===v);
   check(times.length===DATA.opportunities&&times.every(k=>Number.isInteger(k)&&k>=0&&k<=6000));
 }
}
`;
vm.runInNewContext(page.split("<script>")[1].split("</script>")[0]+check,{
 document:{getElementById:id=>els[id]},Option:class{},check:assert,paired,
 setInterval:f=>{next=f;return 1},clearInterval:()=>{next=null},run:()=>next()});
assert.equal(next,null);
console.log("Checked student filters, retention, exploration, linked controls and",paired.length,"external match records");
