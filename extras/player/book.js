/* Each cell is an actual matched start. Values come from checked CSVs. */
"use strict";
(function(){
  const SHOW={
    cat:["race","teach","Jolt","Blitz","Atlas","raceFixed","teachFixed","raceTall","teachTall","raceLowCue","teachLowCue"],
    walk:["race","teach","Walker","raceFixed","teachFixed","raceTall","teachTall","raceLowCue","teachLowCue"],
    physics:["special","common","Walker","flat","silent"],
    pool:["lane2","old body","old point","longer"]
  };
  const LABELS={race:"High specialist",teach:"Height specialist",Walker:"Stride",
    "old point":"Point · root","old body":"Centre · body",lane2:"Surge · lane",longer:"More practice",
    raceLowCue:"High · fixed 12",teachLowCue:"Height · fixed 12",
    raceTall:"High · fixed 40",teachTall:"Height · fixed 40",
    raceFixed:"High · fixed 26",teachFixed:"Height · fixed 26",
    common:"Shared",special:"Event specialist",flat:"More Earth",silent:"Same · no alert"};
  const METRICS={cat:["jumps","clean","hits","all_jumps","finish","metres"],
    pool:["metres","root","rms_drift"],physics:["finish","metres","seconds","changes","goal"]};
  const NAMES={jumps:"Jumps",clean:"Clean",hits:"Hits",all_jumps:"All 7 + finish",
     finish:"Finish",metres:"Body m",root:"Root m",rms_drift:"Drift m",seconds:"Time s",
     changes:"Leads",goal:"Strict"};
  const COLORS={J:"Verified jump",P:"Other clean pass",H:"Contact",C:"Crossed without a full pass","-":"No crossing or contact"};
  const labels=k=>LABELS[k]||k;
  const f=(a,n=2)=>Math.abs(a)<.5*Math.pow(10,-n)?(0).toFixed(n):a.toFixed(n);
  const txt=(v,key,pool)=>["all_jumps","finish","goal"].includes(key)?Math.round(v*100)+"%":f(v,pool?3:2);
  const safe=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const sum=(a,fn)=>a.reduce((s,x)=>s+fn(x),0);
  const bars=c=>c.task==="cat"||c.task==="walk";
  const pct=x=>Math.max(0,Math.min(100,x));
  const strip=(label,n,segments)=>'<div class="bar-line"><span>'+label+'</span><div class="strip">'+segments+
    '</div><strong>'+n+'</strong></div>';
  const span=(c,p,title)=>'<span title="'+safe(title)+'" class="'+c+'" style="width:'+pct(p)+'%"></span>';
  const field=(c,open)=>{
    const keys=Object.keys(c.lanes),top=SHOW[c.task].filter(k=>keys.includes(k));
    return open?[...top,...keys.filter(k=>!top.includes(k))]:top;
  };
  const segments=ev=>ev==="mix"?["0–5 s","5–10 s","10–15 s","15–20 s"]:["0–5 s","5–12 s","12–14 s","14–20 s"];
  const main=(c,who,open)=>{
    const list=field(c,open),pool=c.task==="pool";
    const cols=METRICS[bars(c)?"cat":c.task];
    const header=cols.map(k=>"<th>"+(k==="metres"&&!pool?"Distance m":NAMES[k])+"</th>").join("");
    return '<table><thead><tr><th>Focus on a policy</th>'+header+"</tr></thead><tbody>"+list.map(k=>{
      const runner=c.lanes[k],name=labels(k);
      return '<tr class="'+(who===k?"active":"")+'"><th scope="row"><button type="button" title="'+safe(runner.source)+
        '" data-runner="'+safe(k)+'" aria-pressed="'+(who===k)+'">'+safe(name)+"</button></th>"+
        cols.map(m=>"<td>"+txt(runner.means[m],m,pool)+"</td>").join("")+"</tr>";
    }).join("")+"</tbody></table>";
  };
  function focus(c,who){
    const l=c.lanes[who],a=l.runs,n=a.length,m=l.means;
    let plot="",metric="",explain="",legend="";
    if(bars(c)){
      for(let i=0;i<7;i++){
        const totals=Object.keys(COLORS).map(s=>[s,sum(a,r=>Number(r.bars[i]===s))]);
        plot+=strip("Bar "+(i+1),totals[0][1]+" / "+n,totals.map(([s,q])=>span(s,100*q/n,COLORS[s]+" · "+q)).join(""));
      }
      metric="Green counts verified jumps. Orange indicates contact. Blue shows another clean pass. Purple marks a crossing without full passage. Grey means no crossing or contact.";
      explain="Means per race. Every hurdle counts, including those never reached. Fixed 12, 26 and 40 give the same policy that reading in cm for every real bar. "+
        (c.task==="cat"?"Cat races always run the full 20 seconds.":"A biped race stops on the first fall.");
      if(c.lanes.race.source===c.lanes.teach.source)explain+=" Both specialist roles use the same weights.";
      legend="Number of verified jumps out of seven. Each tile opens the same course for all policies.";
    }else if(c.task==="pool"){
      const mx=Math.max(...Object.values(c.lanes).map(v=>Math.max(v.means.root,v.means.metres)));
      for(const [title,value] of [["Body",m.metres],["Root",m.root]]){
        plot+=strip(title,f(value,3)+" m",span(title==="Body"?"J":"P",100*value/mx,title));
      }
      const ranges=[0,.1,.25,.5,Infinity];
      for(let i=0;i<4;i++){
        const s=sum(a,r=>Number(r.rms_drift>=ranges[i]&&r.rms_drift<ranges[i+1]));
        plot+=strip(["&lt; 0.10","0.1–0.25","0.25–0.5","≥ 0.50"][i],s+" / "+n,span(i>1?"H":"J",100*s/n,"Drift in metres"));
      }
      metric="Top two bars compare point and body displacement. Lower four count races in each range of lateral RMS drift, in metres. Each bin includes its lower edge.";
      explain="The lane objective charges for straying sideways during practice. Rank by mean forward progress of the centre of mass. All swimmers train and race in a planar model.";
      legend="Whole-body metres. Compare the same starting pose across all three stroke objectives.";
    }else{
      const names=segments(c.event);
      const split=names.map((x,i)=>sum(a,r=>r.splits[i])/n);
      const max=Math.max(1,...split.map(Math.abs));
      split.forEach((v,i)=>{plot+=strip(names[i],f(v)+" m",
        span(v<0?"H":c.event!=="earth"&&c.event!=="mix"&&i===2?"J":"P",100*Math.abs(v)/max,names[i]))});
      if(m.post2!==undefined){
        const label=c.event==="mix"?"15–17 s":"12–14 s";
        metric="Restoration ("+label+") "+f(m.post2)+" m. ";
      }
      for(const [key,title] of [["finish","Finish"],["goal","Strict"]]){
        const count=sum(a,r=>r[key]);plot+=strip(title,count+" / "+n,span("J",100*count/n,title));
      }
      metric=(metric||"")+"Mean metres during each interval, including all falls. Bars compare magnitudes within this policy. Orange is backward. "+
        (c.event==="mix"?"Earth → Moon → ice → Earth.":c.event==="earth"?"Conditions stay constant.":"Green at 12–14 s measures the first two seconds back on Earth.");
      explain="Leads count changes of the loaded leading foot. The strict goal also requires a full race, 50 m and late lead changes. "+
        (c.lanes.silent?"No alert hides the specialist’s advance warning while keeping current physics observable.":"");
      legend="Time upright in seconds. Green finishes also meet the strict gait goal. Blue finishes fall short of it.";
    }
    return {plot,metric,explain,legend};
  }
  function tiles(c,who,keys,pos){
    const a=c.lanes[who].runs,pool=c.task==="pool",jump=bars(c);
    const max=pool?Math.max(.01,...a.map(r=>r.metres)):1;
    return a.map((r,j)=>{
      const text=jump?r.jumps:pool?f(r.metres,1):f(r.seconds,1);
      const title="Start "+keys[j]+" · "+text+(jump?" jumps":pool?" m":" s · "+(r.finish?"finish":"fall"));
      const intensity=pct(100*(jump?r.jumps/7:pool?r.metres/max:r.seconds/20));
      const hue=jump||pool?174:r.goal?157:r.finish?207:15;
      const color="hsl("+hue+" 55% "+(15+intensity*.25)+"%)";
      return '<button type="button" title="'+title+'" aria-label="'+title+'" style="background:'+color+
        '" class="'+(j===pos?"selected":"")+'" data-pos="'+j+'" aria-pressed="'+(j===pos)+'">'+text+"</button>";
    }).join("");
  }
  function paired(c,who,open,i){
    const jump=bars(c),pool=c.task==="pool";
    const names=jump?c.course[i].map(([d,h])=>h+' cm<span class="cell">'+d+" m</span>"):
      pool?["Body m","Root m","Drift m"]:[...segments(c.event),...(c.event==="mix"&&c.lanes[who].runs[i].post2!==undefined?["15–17 s*"]:[]),"Leads","Late"];
    const head="<th>Policy</th>"+names.map(s=>"<th>"+s+"</th>").join("")+(pool?"":"<th>Total m</th><th>20 s</th>");
    const body=field(c,open).map(k=>{
      const r=c.lanes[k].runs[i];
      const cells=jump?[...r.bars].map((s,j)=>'<span class="box '+s+'" title="Bar '+(j+1)+' · '+COLORS[s]+'" aria-label="'+COLORS[s]+'">'+s+"</span>"):
        pool?[r.metres,r.root,r.rms_drift].map(v=>f(v,3)):[...r.splits.map(x=>f(x,1)),...(c.event==="mix"&&r.post2!==undefined?[f(r.post2,2)]:[]),r.changes,r.late];
      if(!pool)cells.push(f(r.metres,1),r.finish?"Yes":"Fall");
      return '<tr class="'+(k===who?"active":"")+'"><th scope="row">'+safe(labels(k))+"</th>"+cells.map(x=>"<td>"+x+"</td>").join("")+"</tr>";
    });
    const detail=jump?"J = verified jump · H = hit · P = other clean pass · C = crossed without a full pass · – = no crossing or contact. The headers show each height and its position.":
      pool?"All three values are in metres. Body displacement decides the race.":
      "Distances are in metres. Late counts changes during the last five seconds. Splits can differ from the total by rounding."+
      (c.event==="mix"&&c.lanes[who].runs[i].post2!==undefined?" *15–17 s is part of 15–20 s. It measures the first two seconds back on Earth.":"");
    return {table:"<table><thead><tr>"+head+"</tr></thead><tbody>"+body.join("")+"</tbody></table>",detail};
  }

  // The small checkout carries the displayed results, with seven decimals.
  // Its local download exports the chosen controller without a web request.
  function csvLink(book,c,who){
    const lane=c.lanes[who],r=lane.runs[0];
    const keys=Object.keys(r).filter(k=>k!=="splits");
    const edges=c.event==="mix"?[0,5,10,15,20]:[0,5,12,14,20];
    const splits=(r.splits||[]).map((v,j)=>"m_"+edges[j]+"_"+edges[j+1]+"s");
    const headings=["key","event","level","label","source",...keys,...splits];
    const matrix=lane.runs.map((v,j)=>[book.keys[j],c.event,c.level,who,lane.source,
                                      ...keys.map(k=>v[k]),...(v.splits||[])]);
    const csv=[headings,...matrix].map(row=>row.map(k=>'"'+String(k).replace(/"/g,'""')+'"').join(",")).join("\r\n")+"\r\n";
    return "data:text/csv;charset=utf-8,"+encodeURIComponent(csv);
  }
  function mount(book,query){
    const $=k=>document.getElementById(k);
    const wanted=query.get("event");
    if(["cat","walk","pool","moon","ice","leg","mix","earth"].includes(wanted))$("show").value=wanted;
    if(["high","varied","tower","low"].includes(query.get("level")))$("level").value=query.get("level");
    let who=query.get("policy"),open=false,idx=Math.max(0,book.keys.indexOf(Number(query.get("start")))),c;
    const show=()=>{
      $("key").textContent="#"+book.keys[idx];
      $("starts").innerHTML=tiles(c,who,book.keys,idx);
      const details=paired(c,who,open,idx);
      $("paired").innerHTML=details.table;
      $("detail").textContent=details.detail;
      const ref=$("replay-link");
      if(ref){
        ref.hidden=!bars(c)||!!book.practice||!!book.compact;
        const tag=who.startsWith("race")?"race":"teach";
        const model=tag==="race"?"high-course":"height";
        ref.innerHTML=ref.hidden?"":'<a href="challenge.html?start='+book.keys[idx]+'&amp;athlete='+c.task+'-'+tag+'">Try the '+model+' specialist on this start</a> · The first bar is set to three different heights.';
        if(!ref.hidden&&["high","varied"].includes(c.level)){
          const reading=who.endsWith("Fixed")?"Fixed":who.endsWith("LowCue")?"LowCue":"Tall";
          const label=tag==="race"?"race":"height";
          ref.innerHTML+='<br><a href="course.html?task='+c.task+'&amp;key='+book.keys[idx]+'&amp;level='+c.level+'&amp;role='+tag+'&amp;vs='+reading+'">Watch the '+label+' specialist on the actual seven hurdles</a>';
        }
      }
      $("matrixTitle").textContent=labels(who)+" · Choose a start";
    };
    function draw(){
      const ev=$("show").value,obstacle=["cat","walk"].includes(ev);
      $("levelTitle").hidden=$("level").hidden=!obstacle;
      c=book.cards[ev+(obstacle?"/"+$("level").value:"")];
      const desired=field(c,open);
      if(!desired.includes(who))who=desired[0];
      const every=Object.keys(c.lanes).length===field(c,false).length;
      $("expand").hidden=every;
      $("expand").textContent=open?"Main policies":"All policies";
      $("expand").setAttribute("aria-expanded",String(open));
      $("description").textContent=(book.practice?"Rehearsal · ":"")+book.keys.length+" paired starts per policy · 20 seconds · Separate from the filmed example";
      $("ranking").innerHTML=main(c,who,open);
      $("pick").textContent=labels(who);
      $("checkpoint").textContent=c.lanes[who].source;
      if(book.compact){
        $("download").href=csvLink(book,c,who);
        $("download").download=[c.event,c.level,who].filter(Boolean).join("-").replace(/[^a-z0-9_-]/gi,"-")+".csv";
        $("download").textContent="Policy CSV";
      }else $("download").href="results/comparison/"+c.task+"/starts.csv";
      const row=focus(c,who);
      $("plot").innerHTML=row.plot;
      ["metric","legend","explain"].forEach(k=>$(k).textContent=row[k]);
      show();
    }
    $("show").onchange=()=>{who=null;open=false;draw()};
    $("level").onchange=draw;
    $("expand").onclick=()=>{open=!open;draw()};
    $("ranking").onclick=e=>{
      const button=e.target.closest("button[data-runner]");
      if(button){
        who=button.dataset.runner;
        draw();
        $("ranking").querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
      }
    };
    $("starts").onclick=e=>{
      const button=e.target.closest("button[data-pos]");
      if(button){
        idx=Number(button.dataset.pos);
        show();
        $("starts").querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
      }
    };
    $("forward").onclick=()=>{idx=(idx+1)%book.keys.length;show()};
    $("back").onclick=()=>{idx=(idx+book.keys.length-1)%book.keys.length;show()};
    draw();
  }
  if(typeof module!=="undefined"&&module.exports)module.exports={main,tiles,field,focus,paired,mount};
  else mount(window.BOOK,new URLSearchParams(location.search));
})();
