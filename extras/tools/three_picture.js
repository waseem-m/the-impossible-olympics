/* Optional offline SVG preview. Use system librsvg or an SVG viewer. */
"use strict";
const fs=require("node:fs"),path=require("node:path");
const view=require("../player/three.js");
const [directory,k,athlete,mode,index,file]=process.argv.slice(2);
global.window={};
const switchTest=mode.startsWith("late/");
require(path.resolve(directory,(switchTest?athlete:"start")+"-"+k+".js"));
const s=switchTest?view.change(window.CHANGE_TAPE,...mode.slice(5).split("/").map(Number)):
  view.prepare(window.HEATS[k],athlete,mode);
const i=index==="switch"?s.lanes[1].switchAt:index==="end"?s.n-1:["peak","poses"].includes(index)?s.closest:Number(index);
const bg=fs.readFileSync(path.resolve(directory,switchTest?"../challenge/stadium.jpg":"stadium.jpg")).toString("base64");
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1500" height="864" viewBox="0 0 1500 864">';
svg+='<image width="1500" height="864" xlink:href="data:image/jpeg;base64,'+bg+'"/>';
const rendered=index==="poses"?view.peaks(s,k):view.draw(s,i,k,index==="end");
if(/undefined|NaN|Infinity/.test(rendered))throw Error("Bad frame");
fs.writeFileSync(file,svg+rendered+"</svg>");
console.log(s.key,k,mode,i,s.count??s.delta,s.camera[i].s.toFixed(1));
