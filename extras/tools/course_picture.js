"use strict";
const fs=require("node:fs"),path=require("node:path");
const engine=require("../player/seven.js");
const [root,task,level,k,role,other,lens,point,file]=process.argv.slice(2),name=task+"-"+level+"-"+k;
global.window={};
require(path.resolve(root,name+".js"));
const scene=engine.prepare(window.SEVEN[name],role,other,lens);
let i=Number(point);
if(!Number.isFinite(i)){
  const [id,mark]=point.split("-");
  i=scene.lanes[lens==="orange"?1:0].marks[+id-1][mark];
  if(i<0||i>1000)throw Error("No such event");
}
const defs=engine.definitions(part=>"data:image/jpeg;base64,"+fs.readFileSync(path.resolve(root,part+".jpg")).toString("base64"));
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1600" height="900" viewBox="0 0 1600 900">';
fs.writeFileSync(file,svg+defs+engine.draw(scene,i,lens==="race"?1:.25)+"</svg>");
console.log(task,level,k,role,other,lens,i,scene.lanes.map(l=>l.jumps),scene.camera[i].span.toFixed(1));

