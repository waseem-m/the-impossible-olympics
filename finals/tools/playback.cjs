/* Run the offline system-check page against a local video event fixture.
   This verifies application logic. Real decoding depends on the classroom browser. */
'use strict'
const vm=require('node:vm'), path=require('node:path'), fs=require('node:fs')
const assert=require('node:assert/strict')
const folder=path.resolve(__dirname,'../classroom')
const read=file=>fs.readFileSync(path.join(folder,file),'utf8')
const markup=read('check.html')
const nodes=new Map()
let fault='',open=0,peak=0
class Node{
  constructor(id){this.id=id;this.children=[];this.dataset={}}
  append(...children){this.children.push(...children)}
  removeAttribute(key){delete this[key]}
  load(){
    if(this.id==='sample')return
    if(!this.src){open--;return}
    open++
    peak=Math.max(peak,open)
    const file=path.basename(this.src,'.mp4')
    const row=window.OLYMPICS.reels[file]
    assert.equal(row.path,this.src)
    assert.equal(this.muted,true)
    assert.ok(fs.existsSync(path.resolve(folder,this.src)))
    const manifest=JSON.parse(read(file.startsWith('live-')?'../generated/display/20-81001/'+file+'.json':'../generated/media/'+file+'.json'))
    assert.equal(row.seconds,manifest.frames/50)
    assert.ok(row.seconds>6)
    this.videoWidth=fault==='size'&&file==='medley'?720:1920
    this.videoHeight=1080
    this.duration=row.seconds-(fault==='duration'&&file==='growth'?5:0)
    this.readyState=fault==='seek'&&file==='qualifier'?0:4
    queueMicrotask(()=>{
      if(fault==='missing'&&file==='cup-ice')return this.onerror()
      if(fault==='stall'&&file==='moon')return
      this.onloadedmetadata()
      if(this.src){
        assert.equal(this.currentTime,row.seconds-.4)
        this.onseeked()
      }
    })
  }
  play(){
    assert.equal(this.id,'sample')
    assert.equal(this.muted,false)
    assert.ok(this.src.endsWith('/growth.mp4'))
    if(fault==='play')return Promise.reject(new Error('No playback'))
    queueMicrotask(()=>{this.currentTime=6.02;this.ontimeupdate()})
    return Promise.resolve()
  }
  pause(){this.paused=true}
}
for(const key of markup.matchAll(/id="([^"]+)"/g)){
  assert.ok(!nodes.has(key[1]))
  nodes.set(key[1],new Node(key[1]))
}
const get=id=>nodes.get(id)
const document={getElementById:get,createElement:kind=>new Node(kind)}
const window={}
const world=vm.createContext({document,window,setTimeout:fn=>setImmediate(fn),clearTimeout:clearImmediate})
for(const tag of markup.matchAll(/<script src="([^"]+)" defer>/g))vm.runInContext(read(tag[1]),world)
async function check(){
  assert.equal(get('list').children.length,18)
  const key=get('begin')
  for(fault of ['', 'missing', 'size', 'duration', 'seek', 'stall', 'play', '']){
    const done=key.onclick()
    assert.equal(key.disabled,true)
    await done
    assert.equal(get('health').dataset.state,fault?'error':'ok')
    assert.equal(get('details').open,!!fault)
    assert.equal(get('meter').value,18)
    assert.equal(get('list').children.filter(n=>n.children[1].dataset.state==='error').length,fault&&fault!=='play'?1:0)
    assert.equal(get('sample').paused,true)
    assert.equal(key.disabled,false)
    assert.equal(open,0)
    assert.equal(peak,2)
  }
  console.log("Playback preflight: all 18 files, two active probes, six failure cases and retry passed.")
}
check().catch(e=>{console.error(e);process.exitCode=1})
