/* A static preview from the same functions used by weather.html */
"use strict";
const fs=require("node:fs"),path=require("node:path");
const engine=require("../player/notice.js");
const [dir,event,delay,mode,frame,name]=process.argv.slice(2);
global.window={};
require(path.resolve(dir,"races.js"));
const scene=engine.scene(window.NOTICE,event,+delay);
const drawing=engine.draw(scene,+frame,mode==="stride");
const {world}=engine.at(scene,+frame);
if(/NaN|undefined|Infinity/.test(drawing))throw Error("Bad annotation");
const bg=fs.readFileSync(path.resolve(dir,world+".jpg")).toString("base64");
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1500" height="920" viewBox="0 0 1500 920">';
svg+='<image width="1500" height="920" xlink:href="data:image/jpeg;base64,'+bg+'"/>';
fs.writeFileSync(name,svg+drawing+"</svg>");
