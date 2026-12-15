// Test only the offline program shipped in this repository. Use a fresh, headless browser.
const {chromium}=require("playwright")
const fs=require('node:fs'),path=require('node:path')
const {pathToFileURL}=require('node:url')
const assert=require('node:assert/strict')
const out=path.resolve(__dirname,"../generated/browser")
const index=pathToFileURL(path.resolve(__dirname,"../classroom/index.html"))
const dev=process.argv.includes('--development')
const shots=process.argv.includes('--shots')
fs.mkdirSync(out,{recursive:true})
async function test(){
 const browser=await chromium.launch({executablePath:process.env.CHROME||"/usr/bin/google-chrome",
                 headless:true,args:['--disable-crashpad-for-testing','--disable-crash-reporter','--disable-gpu','--disable-background-networking','--disable-sync']})
 try{
   const page=await browser.newPage({offline:true,viewport:{width:1280,height:720}})
   const failures=[]
   page.on("pageerror",e=>{failures.push(e.message);console.error(e)})
   page.on("console",e=>{if(e.type()==='error'){failures.push(e.text());console.error(e.text())}})
   page.on('request',r=>{if(!r.url().startsWith('file:'))failures.push(r.url())})
   page.setDefaultTimeout(30000)
   if(!dev){
     await page.goto(new URL('check.html',index).href)
     await page.locator('#begin').click()
     await page.waitForFunction(()=>!document.getElementById('begin').disabled)
     const result=await page.locator('#health').innerText()
     assert.equal(result,'All 18 film checks passed')
     if(shots)await page.screenshot({path:path.join(out,'playback-check.png')})
   }
   await page.goto(index.href)
   await page.evaluate(()=>document.fonts.ready)
   const key=async name=>page.keyboard.press(name)
   const current=async id=>assert.equal(await page.locator('#viewport').getAttribute('data-current'),id)
   const snap=async id=>{
     if(shots)await page.screenshot({path:path.join(out,id+'.png')})
   }
   const verified=async id=>{
     await current(id)
     await page.evaluate(()=>document.fonts.ready)
     let anomalies=await page.evaluate(()=>{
       const v=document.querySelector('#viewport')
       const area=v.getBoundingClientRect(),issues=[]
       const els=[...v.querySelectorAll('h1,h2,h3,p,.actions,.field,.pick,.lane,.rail,td,.commands,.launch,.ctrl,.strong,small')]
       for(const e of els){
         const r=e.getBoundingClientRect()
         if(r.right>area.right+2||r.left<area.left-1||r.top<area.top||r.bottom>area.bottom+1||e.scrollWidth>e.clientWidth+5&&e.clientWidth)issues.push('bounds '+e.innerText)
       }
       const a=v.querySelector('.actions')
       if(a){
         let y=a.getBoundingClientRect().top
         for(const e of els)if(!a.contains(e)&&e.getBoundingClientRect().bottom>y-3)issues.push('bottom '+e.innerText)
       }
       return issues
     })
     if(anomalies.length)failures.push([id,anomalies])
     await snap(id)
     console.log("scene",id,anomalies)
   }
   const run=async id=>{
     await current(id)
     const file=await page.evaluate(key=>window.RACE.branch(window.RACE.events[key].movie),id)
     const ready=await page.evaluate(key=>window.OLYMPICS.clips.includes(key),file)
     if(dev&&!ready)return
     assert.equal(ready,true)
     await page.waitForFunction(()=>document.querySelector('#movie').readyState>=2)
     const actual=await page.evaluate(()=>{let v=document.querySelector('#movie');return [v.duration,v.videoWidth,v.videoHeight,v.src]})
     assert.deepEqual(actual.slice(1,3),[1920,1080])
     assert.ok(actual[3].endsWith('/'+file+'.mp4'))
     await page.waitForFunction(()=>document.querySelector('#movie').currentTime>0.06)
     await key('Space')
     await page.waitForFunction(()=>document.querySelector('#movie').paused)
     await page.evaluate(()=>{let v=document.querySelector('#movie');v.currentTime=Math.min(9,v.duration/2)})
     await page.waitForFunction(()=>!document.querySelector('#movie').seeking)
     await snap('video_'+file)
     console.log('play',file,actual[0])
   }
   await verified("start")
   await page.locator('button[data-action="show"]').first().click()
   const route=await page.evaluate(()=>window.RACE.order)
   for(let i=0;i<route.length;i++){
     const s=route[i]
     if(i>0)await key("ArrowRight")
     if(s==='practice'){
       await page.locator('#jump').click()
       assert.equal(await page.locator('#moment').inputValue(),'38')
       assert.equal(await page.locator('#switch0').innerText(),'Earth')
       assert.equal(await page.locator('#fixed0').innerText(),'Moon')
       for(let j=0;j<6;j++)await page.locator('#jump').click()
       assert.equal(await page.locator('#moment').inputValue(),'0')
     }
     if(['camps','choice'].includes(s))await key('2')
     if(s==='vote'){
       await key('Enter')
       await current('vote')
       await key('1')
       await page.evaluate(()=>document.querySelector('#alert').hidden=true)
     }
     const m=await page.evaluate(k=>!!window.RACE.events[k].movie,s)
     if(m)await run(s)
     else await verified(s)
   }
   await key('n')
   await snap('notes')
   await key('Escape')
   await key('Home')
   await current('start')
   await page.locator('button[data-action="cup"]').first().click()
   const cup=await page.evaluate(()=>window.RACE.cup)
   for(let id of cup){
     await current(id)
     if(id==='vote')await key("2")
     if(id==='finale'){
       await run(id)
       assert.ok((await page.locator('#movie').getAttribute('src')).endsWith('/reverse.mp4'))
       await key('ArrowLeft')
       await current('vote')
       break
     }
     await key("ArrowRight")
   }
   await key('c')
   await snap('menu')
   await key('Escape')
   const extras=await page.evaluate(()=>Object.entries(window.RACE.events)
     .filter(([k])=>k!=='start'&&!window.RACE.order.includes(k))
     .map(([k,v])=>[k,Boolean(v.movie)]))
   for(const [k,film] of extras){
     await key('c')
     await page.locator('[data-go="'+k+'"]').click()
     if(film)await run(k)
     else await verified(k)
   }
   await key('Home')
   await key('h')
   await snap('help')
   await key('Escape')
   await key('m')
   assert.ok(await page.evaluate(()=>document.getElementById('movie').muted))
   await page.setViewportSize({width:1024,height:768})
   await key('c')
   await page.locator('[data-go="camps"]').click()
   await page.locator('[data-option="3"]').click()
   assert.equal(await page.locator('#answer').innerText(),'Jolt gets the vote.')
   await verified('camps')
   assert.deepEqual(failures,[])
   console.log("OFFLINE QA PASS",route.length,'chapters, two Medley orders, media, controls and extra views')
 }finally{await browser.close()}
}
test().catch(e=>{console.error(e);process.exitCode=1})

