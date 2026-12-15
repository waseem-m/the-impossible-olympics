// Evaluate our own offline scoreboard with minimal controls and check every cell.
const fs = require("fs"), vm = require("vm");
const js = fs.readFileSync(__dirname+"/data/scoreboard.html","utf8").split("<script>")[1].split("</script>")[0];
const elem = {course:{value:"all"},clock:{value:"2000"},rival:{value:"panel"},body:{},time:{}};
for(const o of Object.values(elem)) o.add=()=>{};
const ctx = {document:{getElementById:n=>elem[n]},Option:class{}};
vm.runInNewContext(js+";this.fn=compute;this.list=groups",ctx);
const [cols,...lines] = fs.readFileSync(__dirname+"/data/summary.csv","utf8").trim().split("\n").map(s=>s.split(","));
let checks=0;
for(const g of ctx.list) for(const f of new Set(lines.map(s=>s[1]))){
  const ref=lines.filter(r=>(r[0]===g||r[0].startsWith(g+"-"))&&r[1]===f);
  for(const v of ["panel","fresh","field",...cols.slice(12)]){
    const vals=ctx.fn(g,f,v,2000);
    const column=({field:"beats_all",fresh:"transfer"})[v]||v;
    ["legal","seconds_legal","by20",column].forEach((k,i)=>{
      const expected=ref.reduce((a,r)=>a+Number(r[cols.indexOf(k)]),0)/ref.length;
      if(!Number.isFinite(expected)||!Number.isFinite(vals[i])||Math.abs(vals[i]-expected)>1e-6)
        throw Error([g,f,k,vals[i],expected].join(" "));
      checks++;
    });
  }
}
console.log(checks,"scoreboard cells verified");
