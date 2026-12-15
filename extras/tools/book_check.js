/* Check the scorebook and exercise the actual controls with exported data. */
"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict"),crypto=require("node:crypto");
global.window={};
const tour=process.argv.includes("--tour");
const path=require("node:path");
const local=p=>path.resolve("player",p);
const ui=require(tour?local("book.js"):"../player/book.js");
const rehearsal=tour?process.argv[3]:process.argv[2];
require(tour?local("score-data.js"):rehearsal?"../"+rehearsal+"/score-data.js":"../player/score-data.js");
const b=window.BOOK;
assert.equal(Boolean(rehearsal),b.practice);
assert.equal(b.keys.length,rehearsal?2:100);
assert.equal(Object.keys(b.cards).length,14);
let total=0,flights=0;
assert.equal(!!b.compact,tour);
if(tour&&rehearsal){
  const compact=window.BOOK;
  require(path.resolve(rehearsal,"score-data.js"));
  assert.deepEqual({...window.BOOK,compact:true},compact);
  window.BOOK=compact;
}
if(!tour)for(const [path,hash] of Object.entries(b.hashes)){
  const source=(rehearsal||"results/comparison")+"/"+path;
  assert.equal(crypto.createHash("sha256").update(fs.readFileSync(source)).digest("hex"),hash);
}
const clean=s=>assert.doesNotMatch(s,/undefined|NaN|Infinity|<script/i);
for(const [name,c] of Object.entries(b.cards)){
  const lanes=ui.field(c,true);
  assert.deepEqual([...lanes].sort(),Object.keys(c.lanes).sort());
  assert(ui.field(c,false).length>=2,name);
  for(const who of lanes){
    for(const html of Object.values(ui.focus(c,who)))clean(html);
    for(const expanded of [true,false]){
      clean(ui.main(c,who,expanded));
      clean(ui.paired(c,who,expanded,0).table);
    }
    const tiles=ui.tiles(c,who,b.keys,b.keys.length-1);
    assert.equal((tiles.match(/data-pos=/g)||[]).length,b.keys.length);
    assert.equal((tiles.match(/class="selected"/g)||[]).length,1);
    clean(tiles);
    const l=c.lanes[who];
    assert.equal(l.runs.length,b.keys.length);
    for(const k of Object.keys(l.means)){
      const average=l.runs.reduce((s,r)=>s+r[k],0)/l.runs.length;
      assert(Math.abs(average-l.means[k])<1e-6);
    }
    for(const r of l.runs){
      total++;
      if(r.bars){
        assert.match(r.bars,/^[JPHC-]{7}$/);
        assert.equal([...r.bars].filter(ch=>ch==="J").length,r.jumps);
        flights+=r.jumps;
      }
      if(r.splits){
        assert(Math.abs(r.splits.reduce((s,x)=>s+x,0)-r.metres)<1e-6);
        if(r.post2!==undefined&&c.event!=="mix")assert.equal(r.post2,r.splits[2]);
        if(!rehearsal&&c.event!=="earth")assert(Number.isFinite(r.post2));
        if(r.goal)assert(r.finish&&r.metres>=50&&r.changes>=20&&r.late>=4);
      }
    }
  }
  for(let i=0;i<b.keys.length;i++){
    clean(ui.paired(c,lanes[0],true,i).table);
  }
}
const html=fs.readFileSync("scorebook.html","utf8"),parts={};
for(const m of html.matchAll(/ id="([^"]+)"/g))parts[m[1]]={querySelector:()=>null,setAttribute(k,v){this[k]=v}};
global.document={getElementById:k=>parts[k]};
parts.level.value="high";
parts.show.value="cat";
ui.mount(b,new URLSearchParams("event=walk&start="+b.keys[0]));
assert.equal(parts.show.value,"walk");
for(const c of Object.values(b.cards)){
  parts.show.value=c.event;parts.level.value=c.level||"high";parts.show.onchange();
  assert.equal(parts.level.hidden,!c.level);
  assert.equal(parts.key.textContent,"#"+b.keys[0]);
  parts.expand.onclick();
  const last=ui.field(c,true).at(-1);
  parts.ranking.onclick({target:{closest:()=>({dataset:{runner:last}})}});
  assert.equal(parts.checkpoint.textContent,c.lanes[last].source);
  if(tour){
    const file=parts.download.href;
    assert.match(file,/^data:text\/csv;charset=utf-8,/);
    const csv=decodeURIComponent(file.split(",")[1]).trim().split("\r\n");
    assert.equal(csv.length,b.keys.length+1);
    assert(csv[1].includes('"'+c.lanes[last].source+'"'));
    assert(csv.at(-1).startsWith('"'+b.keys.at(-1)+'"'));
    assert(parts["replay-link"].hidden);
  }
  parts.back.onclick();assert.equal(parts.key.textContent,"#"+b.keys.at(-1));
  parts.forward.onclick();assert.equal(parts.key.textContent,"#"+b.keys[0]);
  parts.starts.onclick({target:{closest:()=>({dataset:{pos:1}})}});
  assert.equal(parts.key.textContent,"#"+b.keys[1]);
  parts.back.onclick();parts.expand.onclick();
  clean(parts.ranking.innerHTML);clean(parts.paired.innerHTML);
}
console.log("Verified scorebook including",total,"individual results and",flights,"jump marks");

