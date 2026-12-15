/* Offline renderer check on exactly the JS used by the height lab. */
const file=require("node:fs");
const view=require("../player/joints.js");
global.window={};
const [model,height,index,path,mode,lens]=process.argv.slice(2);
require("../player/lab/"+model+".js");
const track=window.TRACKS[model],clip=view.compare(track,Number(height),mode==="physical");
const impact=Math.min(...clip.lanes.map(r=>r.impact<0?Infinity:r.impact));
const time=index==="impact"?impact:index==="peak"?clip.lanes[0].peakAt:index==="cross"?clip.lanes[0].cross:Number(index);
if(!Number.isInteger(time)||time<0||time>=Math.max(...clip.lanes.map(r=>r.poses.length)))throw Error("No such frame for "+model+" at "+height+" cm");
const background=file.readFileSync("player/lab/course.jpg").toString("base64");
let source='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1500" height="760" viewBox="0 0 1500 760">';
source+='<image width="1500" height="760" xlink:href="data:image/jpeg;base64,'+background+'"/>';
source+=view.draw(track,clip,time,lens==="feet"||(lens!=="body"&&index==="impact"))+"</svg>";
if(!Number.isFinite(time)||/NaN|undefined|Infinity/.test(source.slice(source.indexOf('/>',source.indexOf('<image')))))throw Error("Invalid frame");
file.writeFileSync(path,source);
