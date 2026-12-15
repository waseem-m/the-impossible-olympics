/* Preview the same SVG that the classroom sees on a chosen replay tick. */
"use strict";
const fs=require("node:fs"),path=require("node:path");
const engine=require("../player/lanes.js");
const [dir,seed,train,which,mode,frame,name]=process.argv.slice(2);
global.window={};
require(path.resolve(dir,"tapes.js"));
const s=engine.rescored(engine.prepare(window.POOL,+seed,+train),which,mode);
const drawing=engine.draw(s,+frame);
if(/NaN|undefined|Infinity/.test(drawing))throw Error("Invalid display");
const bg=fs.readFileSync(path.resolve(dir,"lane.jpg")).toString("base64");
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1500" height="910" viewBox="0 0 1500 910">';
svg+='<image width="1500" height="910" xlink:href="data:image/jpeg;base64,'+bg+'"/>';
fs.writeFileSync(name,svg+drawing+"</svg>");
