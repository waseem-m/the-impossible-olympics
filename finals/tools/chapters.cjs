/* Dependency-free checks for the classroom application's state machine and data.
   Uses explicit test doubles for DOM events. Browser and media tests are separate. */
const fs=require("node:fs"), vm=require("node:vm"), path=require("node:path")
const assert=require("node:assert/strict")
const root=path.resolve(__dirname,"../classroom"), dev=process.argv.includes("--development")
const read=name=>fs.readFileSync(path.join(root,name),"utf8")
const write=path.resolve(root,'../generated/chapters')
fs.mkdirSync(write,{recursive:true})
const ids=new Map(), listeners={}
class Target {
  constructor(id,markup=''){
    this.id=id; this.handlers={};this.style={};this.dataset={};this.attributes={};this.value=0
    this.hidden=false;this.open=false;this.paused=true;this.currentTime=0
    this.classList={add(){},remove(){}}
    this.innerHTML=markup
  }
  addEventListener(name,cb){this.handlers[name]=cb}
  fire(name,e){this.handlers[name]?.(e)}
  showModal(){this.open=true}
  close(){this.open=false;this.fire("close")}
  play(){this.paused=false;this.fire("play");return Promise.resolve()}
  pause(){this.paused=true;this.fire("pause")}
  blur(){}
  replaceChildren(){this.innerHTML=""}
  matches(){return false}
  setAttribute(k,v){this.attributes[k]=v}
  removeAttribute(k){delete this[k]}
  closest(){return this}
}
class Button extends Target{}
const get=id=>{
  if(!ids.has(id))ids.set(id,new Target(id))
  return ids.get(id)
}
const options=()=>[...get("viewport").innerHTML.matchAll(/data-option="(\d+)"/g)].map(v=>{
  const b=new Button()
  b.dataset.option=v[1]
  return b
})
const document={
  getElementById:get,
  querySelectorAll:s=>s==='[data-option]'?options():[],
  querySelector:s=>options().find(b=>s==='[data-option="'+b.dataset.option+'"]')
}
const h=read("index.html")
for(const m of h.matchAll(/id="([^"]+)"/g))get(m[1])
const window={addEventListener(k,cb){listeners[k]=cb}}
const context=vm.createContext({window,document,HTMLButtonElement:Button,console,setTimeout(){},clearTimeout(){}})
for(const m of h.matchAll(/<script defer src="([^"]+)"/g))vm.runInContext(read(m[1]),context,{filename:m[1]})
const {pages,events,order,cup,choices,branch}=window.RACE, data=window.OLYMPICS
const key=k=>listeners.keydown({key:k,preventDefault(){}})
const click=attrs=>{
  const el=new Button()
  el.dataset=attrs
  get('studio').fire('click',{target:el})
}
const check=id=>{
  assert.equal(get("viewport").attributes['data-current'],id)
  const film=events[id].movie
  if(film){
    if(dev&&!data.clips.includes(branch(film)))return
    assert.equal(get('movie').src,"../stadium/video/"+branch(film)+".mp4")
    assert.ok(fs.existsSync(path.resolve(root,get('movie').src)))
    return
  }
  const html=get("viewport").innerHTML
  if(!dev)assert.doesNotMatch(html,/NaN|undefined|needs the study|Infinity|unavailable/)
  const unique=[...html.matchAll(/id="([^"]+)"/g)].map(m=>m[1])
  assert.equal(new Set(unique).size,unique.length)
  assert.match(html,/^<section /)
  for(const m of html.matchAll(/(?:src="|url\()(artwork\/[\w.-]+)/g))assert.ok(fs.existsSync(path.join(root,m[1])))
  fs.writeFileSync(path.resolve(write,id+".html"),html)
}
check("start")
for(const p of Object.keys(events).filter(x=>x!=='start'))assert.ok(window.NOTES[p]?.length>=2,"Missing notes for "+p)
key("Enter")
for(let i=0;i<order.length;i++){
  const id=order[i]
  if(i)key("ArrowRight")
  check(id)
  if(id==="practice"){
    get("moment").value=0
    for(let t=0;t<256;t++){
      get("moment").value=t
      get("moment").oninput()
      const expect=["Earth","Earth","Earth","Ice","Moon","Weak leg"]
      for(const which of ["fixed","switch"]){
        const values=Array.from({length:6},(_,i)=>get(which+i).textContent)
        assert.deepEqual(values.sort(),expect)
      }
    }
    get("jump").onclick();assert.equal(get("moment").value,0)
    get("jump").onclick();assert.equal(get("moment").value,38)
    assert.equal(get("switch0").textContent,"Earth")
    assert.equal(get("fixed0").textContent,"Moon")
  }
  if(id==="vote"){key("Enter");check("vote");key("1")}
  if(id==="camps"){key("3");assert.equal(choices.champion,3)}
  if(id==="choice"){click({option:"2"});assert.equal(choices.method,2)}
  if(id==="finale")assert.equal(branch("branch"),"medley")
  if(id==="body"){
    key("c");click({go:"evidence"});check("evidence")
    key("ArrowLeft");check(id)
  }
  key("n")
  assert.ok(get("drawer").open)
  click({action:"close"})
}
key("ArrowRight");check("start")
click({action:"cup"})
for(let i=0;i<cup.length;i++){
  if(i)key("Enter")
  check(cup[i])
  if(cup[i]==="vote")key("2")
}
assert.equal(branch("branch"),"reverse")
key("ArrowLeft");check("vote")
key("ArrowLeft");check("sleepy")
key("c");click({go:"ppo"});check("ppo")
key("ArrowLeft");check("sleepy")
key("ArrowRight");check("vote")
for(let id in events){
  if(order.includes(id)||id==="start")continue
  key("c");click({go:id});check(id)
  if(id==="clipping"){
    const marks=()=>[0,1].map(i=>get('terms'+i).textContent)
    const initial=marks()
    assert.equal(get('density').textContent,'Ratio  1.377')
    for(let x=400;x<=1600;x++){
      get('ratio').value=x
      get('ratio').oninput()
      const ratio=x/1000
      for(const [i,entry] of data.pilot.entries()){
        const value=Number(marks()[i].split(' = ')[1].replace('−','-'))
        const target=entry.gae*(i?Math.min(1.2,ratio):Math.max(.8,ratio))
        assert.ok(Math.abs(target-value)<.0000051)
        assert.ok(Number(get('dot'+i).attributes.cy)>=56.999&&Number(get('dot'+i).attributes.cy)<=173.001)
      }
    }
    get('restoreRatio').onclick()
    assert.deepEqual(marks(),initial)
  }
}
key("Home");check("start")
key("Enter");check("growth")
const v=get("movie")
v.error={code:4}
v.currentSrc='file:///demo/stadium/video/growth.mp4'
v.fire('error')
assert.ok(v.hidden)
assert.ok(get('viewport').innerHTML.includes('stadium/video/growth.mp4'))
v.error=null
key('r');check("growth")
assert.equal(v.hidden,false)
key("ArrowRight");check("camps")
key("Home");check("start")
if(!dev){
  assert.equal(data.reliability.length,4)
  assert.equal(data.lengths.length,20)
  assert.equal(data.walker_forks_summary.length,12)
  assert.equal(data.bank_check.length,36)
  for(const r of data.bank_check){
    assert.ok(Math.abs(r.cohort+r.starts-r.total)<1e-9)
    assert.ok(Math.abs(r.new_new-r.old_old-r.total)<1e-9)
  }
  for(const r of data.reliability)assert.ok(r.goal8<=r.goal4&&r.goal4<=r.goal1&&r.goal1<=r.finish)
  for(const r of data.lengths.filter(x=>x.name==="Biped"))assert.ok(r.finish<=r.through_20s)
  assert.equal(data.paired.length,8)
  assert.equal(data.pilot.length,2)
  for(let r of data.paired)assert.ok(Math.abs(r.S+r.C-r.T)<1e-9)
  assert.ok(data.pilot[0].gae<0&&data.pilot[1].gae>0)
  assert.equal(data.walker_test.filter(x=>x.classroom===1).length,1)
}
console.log("Validated",Object.keys(events).length,"views,",order.length,"scheduled chapters, both final votes, 256 practice ticks, 1,201 PPO ratios and return paths. Development mode:",dev)
