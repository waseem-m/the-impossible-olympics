// Local interaction check, including keyboard selection before and after a reveal.
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[2],"utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const rehearsal = html.includes("Short pilot rehearsal");
const cards = Array.from(html.matchAll(/data-film="([^"]+)" data-question="([^"]+)">[^]*?<\/small>\s*([^<]*)<\/button>/g),
 ([,film,question,title])=>({dataset:{film,question},lastChild:{textContent:title},setAttribute(k,v){this[k]=v}}));
const choices = Array.from(html.matchAll(/name="coach" value="([^"]+)"/g),
 ([,value])=>({value,click(){this.onchange()}}));
const totals = Array.from(html.matchAll(/class="score">([\d,]+) \/ ([\d,]+)[^%]+?([\d.]+)%/g));
const counts = Array.from(html.matchAll(/<svg class="hint"[\s\S]+?aria-label="(\d+)[^"]+">([\s\S]+?)<\/svg>/g));
const lineup = ["Flight_School","Red_Light_Green_Light","Graduation_Day","The_Lane_Swap","The_Second_Clock"];
const expected = rehearsal ? lineup.slice(0,1) : lineup;
assert.deepEqual(cards.map(c=>c.dataset.film.split("/").pop()),expected.map(name=>name+".mp4"));
assert.equal(html.match(/<video [^>]*src="([^"]+)"/)[1],cards[0].dataset.film);
assert.equal(choices.length,5);
assert.equal(totals.length,5);
assert.equal(counts.length,5);
for (let i=0; i<choices.length; i++) {
 const [,passes,total]=totals[i];
 const d=Number(total.replaceAll(",","")), n=Number(passes.replaceAll(",",""));
 assert.equal(d,rehearsal ? 48 : 1536);
 assert(n>=0 && n<=d);
 const line = totals[i][0].match(/([0-9]+\.[0-9])%/)[1];
 assert(Math.abs(Number(line)-100*n/d)<=0.050001);
 assert.equal(Number(counts[i][1]),i===0 ? 128 : 64);
 assert.equal(counts[i][2].split("<rect").length-1,Number(counts[i][1]));
}
let active=false, listener;
const elements={
 ballot:{classList:{toggle(name){assert.equal(name,"grading");active=!active;return active}}},
 screen:{pause(){},load(){},play(){},setAttribute(k,v){this[k]=v}},
 pick:{},reveal:{setAttribute(k,v){this[k]=v}},open:{setAttribute(k,v){this[k]=v}},prompt:{}
};
const document={
 getElementById:id=>elements[id],
 querySelectorAll:key=>key==="button[data-film]"?cards:choices,
 addEventListener(name,fn){assert.equal(name,"keydown");listener=fn}
};
vm.runInNewContext(script,{document});
for (let i=0;i<choices.length;i++){
 listener({key:String(i+1),preventDefault(){}});
 assert(elements.pick.textContent.endsWith(choices[i].value));
 elements.reveal.onclick();
 assert(active);
 for (const key of [{ctrlKey:true},{metaKey:true},{altKey:true},{repeat:true},{target:elements.screen}]){
   listener({key:String(1+(i+2)%5),...key});
   assert(elements.pick.textContent.endsWith(choices[i].value));
 }
 for (const c of cards){
   c.onclick();
   assert.equal(elements.prompt.textContent,c.dataset.question);
   assert.equal(elements.screen.src,c.dataset.film);
   assert.equal(elements.screen["aria-label"],c.lastChild.textContent.trim());
   assert.equal(elements.open.href,c.dataset.film);
   assert.equal(c["aria-pressed"],"true");
   assert.equal(cards.filter(z=>z["aria-pressed"]==="true").length,1);
   assert(active);
 }
 elements.reveal.onclick();
 assert(!active);
}
console.log("Class can select all five coaches and toggle real fractions alongside",cards.length,"film(s).");
