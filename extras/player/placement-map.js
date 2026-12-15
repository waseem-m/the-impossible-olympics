/* Move the first bar without leaving the common-start comparison. */
"use strict";
const placementMap=(()=>{
  const get=id=>document.getElementById(id);
  const labels={J:"verified jump",H:"collision",O:"other outcome"};
  const css={J:"made",H:"touch",O:"other"};
  function mount(records,apply){
    const view=get("positions"),box=get("move-map"),run=get("runup"),stage=get("work-area");
    const err=get("load-note"),picker=get("run-picker");
    const byName=new Map();
    for(const row of Object.values(records)){
      const base=row.places.find(r=>r.x===row.normal).tag;
      byName.set(base,row);
    }
    let selected=null,ticket=0,current=null,pressed=null,tab=null;
    let mode=true,rowHeads=[],colHeads=[],buttons=[],tableRows=[];
    function message(s="",pending=false){
      err.textContent=s;
      err.hidden=!s;
      stage.inert=pending;
      stage.setAttribute("aria-busy",String(pending));
    }
    function caption(el){
      get("map-reading").textContent=el.title;
    }
    function cursor(el){
      if(tab)tab.tabIndex=-1;
      tab=el;
      el.tabIndex=0;
    }
    function visit(r,h,scroll=false,atImpact=false){
      const id=++ticket;
      const conf=byName.get(get("start").value);
      const tag=r?r.tag:get("start").value;
      const error=()=>{
        if(ticket!==id)return;
        message("This local recording could not be loaded. Keep player/lab beside the other player files and retry.");
        if(current){
          get("start").value=current.base;
          run.value=String(current.db.bar);
          view.hidden=picker.hidden=!selected;
        }
      };
      const ready=()=>{
        if(ticket!==id)return;
        const data=window.TRACKS[tag];
        if(!data||conf&&(data.key!==conf.key||data.bar!==r.x||data.source!==conf.source)){
          error();return;
        }
        current={db:data,base:get("start").value};
        message();
        if(selected!==conf)pressed=null;
        selected=conf;
        view.hidden=picker.hidden=!selected;
        if(r)run.value=String(r.x);
        apply(data,h,atImpact);
        if(scroll){
          stage.scrollIntoView({behavior:"instant",block:"start"});
          get("play").focus({preventScroll:true});
        }
      };
      if(Object.hasOwn(window.TRACKS,tag)){ready();return;}
      // Every filename must originate inside our static manifest.
      if(!r||!conf.places.includes(r)||!/^place-(cat|biped|seven)-[0-9]+-[0-9]+$/.test(tag)){
        error();return;
      }
      message("Loading the "+r.x+" m recording from this folder…",true);
      const s=document.createElement("script");
      s.onload=()=>{s.remove();ready();};
      s.onerror=()=>{s.remove();error();};
      s.src="player/lab/"+tag+".js";
      document.head.append(s);
    }
    function choose(placement,impact=false){
      const conf=byName.get(get("start").value);
      run.replaceChildren();
      if(!conf){visit(null,null,false,impact);return;}
      const picked=conf.places.find(r=>r.x===placement)||conf.places.find(r=>r.x===conf.normal);
      for(const r of conf.places){
        const op=document.createElement("option");
        op.value=String(r.x);
        op.textContent=r.x.toFixed(1)+" m"+(r.x===conf.normal?" · original":"");
        run.append(op);
      }
      picker.hidden=false;
      run.value=String(picked.x);
      run.onchange=()=>{
        const rec=conf.places.find(r=>r.x===Number(run.value));
        if(rec)visit(rec);
      };
      visit(picked,null,false,impact);
    }
    function build(){
      rowHeads=[];colHeads=[];buttons=[];tableRows=[];tab=null;
      box.replaceChildren();
      const desc=mode?"a 12 cm hurdle":"the same obstacle with a 12 cm reading";
      get("map-title").textContent="Start "+selected.key+"   /   "+selected.title;
      get("map-label").textContent="Top half shows the true reading. Bottom half shows "+desc+". Use the arrow keys, then Enter.";
      const title=(s,c)=>{
        const el=document.createElement("span");
        el.textContent=s;el.className=c;box.append(el);return el;
      };
      title("m / cm","x-label");
      for(let h=10;h<=42;h++)colHeads.push(title((h%2===0)?h:"","cm-label"));
      const table=document.createElement("table");
      table.innerHTML="<thead><tr><th>Run-up</th><th>12 cm</th><th>26 cm</th><th>40 cm</th><th>40 ↓ 12</th></tr></thead>";
      const body=document.createElement("tbody");table.append(body);
      const zone=get("position-counts");zone.replaceChildren();zone.append(table);
      for(const [i,r] of selected.places.entries()){
        rowHeads.push(title(r.x.toFixed(1)+" m","x-label"));
        const row=[];
        for(let h=10;h<=42;h++){
          const u=r.true[h-10],v=mode?r.true[2]:r.low[h-10];
          const el=document.createElement("button");
          row.push(el);el.tabIndex=-1;
          el.setAttribute("aria-pressed","false");
          el.title=r.x+" m run-up · "+h+" cm · Blue "+labels[u]+" · Orange "+labels[v];
          el.setAttribute("aria-label",el.title);
          el.innerHTML='<span class="'+css[u]+'"></span><span class="'+css[v]+'"></span>';
          el.onclick=()=>visit(r,h,true);
          el.onmouseenter=el.onfocus=()=>caption(el);
          el.onkeydown=e=>{
            const delta={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];
            if(!delta)return;
            e.preventDefault();
            const next=buttons[i+delta[0]]?.[h-10+delta[1]];
            if(next){cursor(next);next.focus();}
          };
          box.append(el);
        }
        buttons.push(row);
        const tr=document.createElement("tr");
        const cell=document.createElement("th");
        cell.textContent=r.x.toFixed(1)+" m";cell.scope="row";tr.append(cell);
        for(const key of ["low","mid","high","under"]){
          const td=document.createElement("td");
          td.textContent=r.rates[key];
          td.style.backgroundColor="rgba(51,194,160,"+(.05+.4*r.rates[key]/24)+")";
          tr.append(td);
        }
        body.append(tr);tableRows.push(tr);
      }
      box.onmouseleave=()=>{if(pressed)caption(pressed);};
    }
    function show(db,h,physical){
      if(!selected)return;
      if(!pressed||mode!==physical){mode=physical;build();}
      const index=selected.places.findIndex(r=>r.x===db.bar);
      if(pressed)pressed.setAttribute("aria-pressed","false");
      pressed=buttons[index][h-10];
      pressed.setAttribute("aria-pressed","true");
      cursor(pressed);caption(pressed);
      colHeads.forEach((el,j)=>el.classList.toggle("current",j===h-10));
      rowHeads.forEach((el,j)=>el.classList.toggle("current",j===index));
      tableRows.forEach((el,j)=>el.classList.toggle("current",j===index));
    }
    return {show,choose};
  }
  return {mount};
})();
if(typeof module!=="undefined")module.exports=placementMap;
