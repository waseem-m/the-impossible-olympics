/* Add the extension to a COPY of the published presentation. */
"use strict";
(() => {
  const D=window.OLYMPICS, S=window.SPECIAL, R=window.RACE, N=window.NOTES;
  const {events,pages,order}=R;
  const source=[...order];
  if(S.samples!==100) document.title="TEST FIT • "+S.samples+" starts";
  const f=(n,d=2)=>Number(n).toFixed(d).replace(/^-0\.00$/,"0.00").replace(/^-/,"−");
  const clip=(id,title,name,tip)=>{
    events[id]={title,movie:name};
    if(!D.clips.includes(name))D.clips.push(name);
    N[id]=["Optional specialist event",tip,"20 s • Exhibition start 81001 • See the specialist report for all paired comparisons."];
  };
  // Keep the bonus film, original walker chapter and ending in the chapter menu.
  events.firstFinish={title:"Original closing results"};
  pages.firstFinish=pages.finish;
  N.firstFinish=["Optional",...N.finish.slice(1)];
  for(const id of ["loophole","stride"])N[id][0]="Optional";
  clip("heightTest","How high is high enough?","jump","Will a different number change a jump?");
  const field=[];
  for(const [id,title,cue] of S.games){
    clip("field-"+id,title,"race-"+id,cue);
    field.push("field-"+id);
  }
  for(const [name,title,cue] of S.options){
    clip("demo-"+name,title,name,cue);
    N["demo-"+name][2]="Selected practice examples. Each film identifies the start or test it shows.";
  }
  R.field=field.concat("fieldTable");
  const button=(action,text,cls="")=>'<button class="'+cls+'" data-action="'+action+'">'+text+'</button>';
  const replace=(id,x,y)=>{
    const fn=pages[id];pages[id]=()=>fn().replace(x,y);
  };
  replace("start","Start the show","15 min show");
  replace("start","Race only","Cup");
  replace("start","</nav>",button("field","Specialists")+"</nav>");
  replace("start","</small>",' &emsp; <a target="_blank" rel="noopener" href="../SHOW.md">Run sheet</a></small>');
  replace("body","Does this count?","Match the practice");
  replace("repeat","Watch the walker","Try the hurdles");
  replace("evidence","../generated/figures/index.html","../Specialist_Events.pdf");
  replace("evidence","Open the figure gallery and its source data","Specialist report");
  replace("evidence","Specialist report</a>",'Specialist report</a> &emsp; <a href="../report/Impossible_Olympics.pdf" target="_blank" rel="noopener">Main report</a>');
  const report='<a target="_blank" rel="noopener" href="../Specialist_Events.pdf">Specialist report</a>';
  const compare=(label,...values)=>'<tr><td>'+label+'</td>'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
  const board=(headers,rows)=>'<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>compare(...r)).join('')+'</tbody></table>';
  const endButtons='<div class="actions"><div class="answer">'+report+' &emsp; '+button("menu","Chapters")+'</div>'+button("home","Home","launch")+'</div>';
  const body=(name,v)=>'<div class="kicker">'+name+'</div>'+v;
  const racing=t=>S.race[t].map(x=>f(x));
  const run=ev=>S.run[ev].map(r=>Math.round(S.samples*r[0]));
  pages.finish=()=>{
    const first=D.contrasts.find(r=>r.event==="All"&&r.cut==="finish"&&r.metric==="T");
    const fresh=D.repeat_estimates.find(r=>r.event==="All"&&r.cut==="finish"&&r.metric==="T");
    const finishes=run("leg");
    return '<section class="stage final-show"><h2>What did practice change?</h2><div class="two"><div class="col">'+
      body('12.8 s &nbsp; / &nbsp; Switching', '<h3>One race can mislead</h3><p>Jolt’s switching gain averaged <strong>'+f(first.mean)+' m</strong> in eight pairs and <strong>'+f(fresh.mean)+' m</strong> in sixteen new pairs.</p>'+
        '<p>Changing physics during practice gave no dependable overall edge.</p>')+'</div><div class="col">'+
      body('20 s &nbsp; / &nbsp; Specialist events','<h3>Change what the runner sees</h3>'+
        board(["Jumps of 7","Fixed 26","Fixed 40","True cm"],[["Cat",...racing("cat")],["Biped",...racing("walk")]])+
        '<p class="fine">One racing policy per body. Same 100 high courses, 30–42 cm.</p>'+
        '<p>Weak drive finishes out of '+S.samples+'<br>Flat <strong>'+finishes[0]+'</strong> · Shared <strong>'+finishes[1]+'</strong> · Specialist <strong>'+finishes[2]+'</strong></p>')+
      '</div></div><div class="actions"><div class="answer">'+report+' &emsp; '+button("menu","All chapters")+'</div>'+button("field","Eight more events","launch")+'</div></section>';
  };
  events.fieldTable={title:"What repeated across starts?"};
  N.fieldTable=["After the specialists","Each filmed race was just one start. We tested all 100 starts per controller. On the right, compare finish counts. Stride practised on Earth. Switch covered all four changes. Compare the narrow difference on ice with the larger difference under weak drive. The report also gives distances including falls. The swimmer experiment has five independent training pairs. One specialist is selected per event. Only the sensor comparison on the left holds the policy fixed.","See the 20-second supplement, pages 13, 34–36 and 43."];
  const pairs=S.pool.map(x=>f(x));
  pages.fieldTable=()=>'<section class="stage final-show"><h2>What repeated across starts?</h2>'+
    '<p class="intro">20 s &nbsp; / &nbsp; 100 paired starts &nbsp; / &nbsp; Development extension</p>'+
    '<div class="two"><div class="col">'+body('Hurdles &nbsp; / &nbsp; Same policy',
       board(["Jumps of 7","Fixed 26","Fixed 40","True cm"],[["Cat",...racing("cat")],["Biped",...racing("walk")]])+
       '<p class="fine">Each course has seven 30–42 cm hurdles. Only the readings change.</p>')+
       body("Pool &nbsp; / &nbsp; Five training pairs",'<p>Root reward yielded <strong>'+pairs[0]+' m</strong> of whole-body travel. Whole-body reward yielded <strong>'+pairs[1]+' m</strong>.</p>')+'</div>'+
    '<div class="col">'+body('Biped &nbsp; / &nbsp; Different policies',
       board(["Event","Flat","Shared","Specialist"],[["Moon",...run("moon")],["Ice",...run("ice")],["Leg",...run("leg")],["Medley",...run("mix")]])+
       '<p class="fine">Finishes out of '+S.samples+'. The shared runner raced all four events. Each event has a separate specialist.</p>')+'</div></div>'+endButtons+'</section>';
  order.splice(0,order.length,...source.filter(k=>k!=="loophole").map(k=>k==="stride"?"heightTest":k));
  const timed={growth:42,camps:19,earth:22,body:42,practice:40,ppo:62,choice:28,methods:22,learn:49,spread:34,
    moon:34,butter:28,sleepy:28,vote:20,finale:25,pairs:42,mirror:47,swap:45,swaplab:54,repeat:43,heightTest:90,finish:45};
  const time=s=>Math.floor(s/60)+":"+String(s%60).padStart(2,"0");
  N.heightTest=["","These are separate 20-second hurdle specialists. One policy controls every copy of each body. We change just the height of the first solid barrier. Look at the lowest point on the athlete, then the landing. Could all that be a collision? Now the barrier is a marker, so it cannot push back. And now the obstacle stays at forty centimetres but the sensors disagree. Which readings actually help? The result cards use all one hundred starts. Watch for a different answer with the biped.","The two examples were chosen in development. The two cards measure those exact film checkpoints. The closing table is a different comparison with the seven-bar racers."];
  N.finish=["","Across independent training pairs we found no reliable overall benefit from switching. Another question is whether a trained controller uses the information it gets. We race each policy on the very same courses three times. We change only the height reading. Watch the cat. Calling every bar forty centimetres can work well on high courses. A response to a cue need not be an advantage. Separately we taught a biped to cope with weak drive. Extra training and advance warning can matter, so we report those policies separately. Our films show what can happen once. The paired comparisons tell us how often.","Stop for questions. Specialists plays eight optional films. C opens the jump review, collision check and other evidence."];
  let t=0;
  for(const id of order){
    if(!timed[id]||!N[id]) throw Error("Missing speaker cue "+id);
    const start=t;t+=timed[id];N[id][0]=time(start)+"–"+time(t);
  }
  R.elapsed=t;
  R.seconds=timed;
})();

