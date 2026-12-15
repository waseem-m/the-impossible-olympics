/* Six-dimensional Gaussian example, detached from playback and scoring. */
"use strict";
const firstCommand=(()=>{
  function clamp(x){return Math.min(Math.max(x,-1),1);}
  const get=id=>document.getElementById(id);
  function commands(item,h,z){
    if(!Number.isInteger(h)||h<10||h>42)throw new Error("Choose a recorded height");
    return item.sd.map((s,i)=>{
      const two=[item.mu[h-10][i],item.mu[2][i]];
      const raw=two.map(m=>m+(z?s*z[i]:0));
      return {s,raw,cmd:raw.map(clamp)};
    });
  }
  function mount(data,choose,watch){
    const block=get("command"),table=get("command-table"),button=get("sample"),mean=get("greedy");
    let pick=null,cm=40,draw=-1;
    const name={
      walk:["Right hip","Right knee","Right ankle","Left hip","Left knee","Left ankle"],
      cat:["Rear thigh","Rear shin","Rear foot","Front thigh","Front shin","Front foot"]
    };
    const val=x=>x.toFixed(3).replace(/^-0\.000$/,"0.000").replace("-","−");
    const stick=(x,cls)=>{
      const a=50+Math.min(0,x)*50,b=Math.abs(50*x);
      return '<div class="signal '+cls+'"><span style="left:'+a+'%;width:'+b+'%"></span></div>';
    };
    function drawRows(){
      const sample=draw>=0;
      const rows=commands(pick,cm,sample?data.z[draw]:null);
      mean.classList.toggle("accent",!sample);button.classList.toggle("accent",sample);
      mean.setAttribute("aria-pressed",String(!sample));
      get("draw-number").textContent=sample?"Draw "+(draw+1)+" of "+data.z.length+" · Illustration only":"Deterministic replay";
      button.textContent=sample?"Draw again":"Draw a training example";
      get("command-time").textContent="At "+pick.reveal_s.toFixed(3)+" s the torso is "+pick.distance.toFixed(2)+" m from the hurdle. The bodies are still identical.";
      get("command-height").value=cm;
      get("cm-value").textContent=cm+" cm";
      get("which-input").textContent=sample?"Illustration only. Add a standard normal draw times σ to each mean, then apply the motor limits. Playback stays deterministic.":"These are the six motor commands at the first height reading. Both lanes use the same frozen weights.";
      get("raw-blue").textContent=sample?"Blue sample":"Blue mean";
      get("raw-orange").textContent=sample?"Orange sample":"Orange mean";
      table.innerHTML=rows.map(({s,raw,cmd},i)=>'<tr><th scope="row">'+name[pick.task][i]+'</th><td>'+val(s)+'</td><td>'+val(raw[0])+'</td><td>'+val(raw[1])+'</td><td class="signals">'+stick(cmd[0],"blue")+stick(cmd[1],"amber")+'</td><td class="ice">'+val(cmd[0])+'</td><td class="orange">'+val(cmd[1])+'</td></tr>').join("");
      const changed=rows.filter(r=>Math.abs(r.cmd[0]-r.cmd[1])>.001).length;
      const limited=rows.filter(r=>r.raw.some(v=>Math.abs(v)>=1)).length;
      get("command-result").textContent=changed+" of 6 command pairs differ by more than 0.001. "+
        limited+" of 6 joints reach a limit in at least one lane. "+(sample?"Return to recorded commands to see the actual decision.":"The rest of the jump depends on many more decisions.");
    }
    get("command-height").oninput=()=>choose(Number(get("command-height").value));
    get("watch-command").onclick=watch;
    mean.onclick=()=>{draw=-1;drawRows();};
    button.onclick=()=>{draw=(draw+1)%data.z.length;drawRows();};
    return (db,h)=>{
      const key=Object.keys(data.tracks).find(k=>{
        const r=data.tracks[k];
        return r.sha256===db.sha256 && r.source===db.source && r.x===db.bar && r.start===db.key;
      });
      block.hidden=!key;
      if(!key)return;
      const next=data.tracks[key];
      if(next!==pick)draw=-1;
      pick=next;cm=h;
      drawRows();
    };
  }
  return {mount,commands};
})();
if(typeof module!=="undefined")module.exports=firstCommand;
