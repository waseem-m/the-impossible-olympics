"use strict";
(() => {
  const $ = id => document.getElementById(id)
  const { events, pages, cup, order, choices, wire, details, branch } = window.RACE
  const studio=$('studio'), v=$('movie'), screen=$('viewport'), hud=$('hud'), dialog=$('drawer')
  const control=$('position'), audio=$('sound'), banner=$('alert'), toggle=$('toggle')
  let route=order, current='start', history=[], hideId, flashId, dispose, keepPlaying=false, begun=0, mode='show'
  let fileName='', free=false
  v.volume=.46
  const note=(s,d=2250) => {
    banner.textContent=s
    banner.hidden=false
    clearTimeout(flashId)
    flashId=setTimeout(()=>banner.hidden=true,d)
  }
  const format=sec=>String(Math.floor(sec/60))+':'+String(Math.floor(sec%60)).padStart(2,'0')
  const place=()=>route.indexOf(current)
  const full=async()=>{
    try{
      if(document.fullscreenElement)await document.exitFullscreen()
      else await document.documentElement.requestFullscreen()
    }catch{note("Use the browser’s fullscreen key.")}
  }
  const status=()=>{
    toggle.hidden=v.hidden
    toggle.textContent=v.ended?'Replay':v.paused?'Play':'Pause'
    audio.textContent=v.muted?'Sound off':'Sound on'
    $('progress').hidden=v.hidden
    const n=place()
    let caption=events[current]?.title||current
    if(!v.hidden && v.duration)caption+='    '+format(v.currentTime)+' / '+format(v.duration)
    $('chapter').textContent=(n<0||free?'':(n+1)+' / '+route.length+'     ')+caption
  }
  const expose=()=>{
    if(dialog.open || current==='start')return
    hud.classList.add('on')
    hud.classList.remove('off')
    clearTimeout(hideId)
    hideId=setTimeout(()=>{
      if(hud.matches(':hover') || hud.matches(':focus-within'))return
      hud.classList.remove('on')
      setTimeout(()=>{ if(!hud.matches('.on'))hud.classList.add('off') },275)
    },1900)
  }
  const unavailable=()=>{
    if(!fileName || !/^[a-z0-9-]+$/.test(fileName))return
    banner.hidden=true
    v.hidden=true
    screen.hidden=false
    screen.innerHTML='<section class="stage"><div class="kicker">Offline playback</div>'+
      '<h2>'+events[current].title+'</h2>'+
      '<p class="intro">This browser could not play the film. Open the matching MP4 in a local video player.</p>'+
      '<p style="margin-top:3cqw"><a href="../stadium/video/'+fileName+'.mp4" target="_blank" rel="noopener" style="color:var(--gold)">'+
      'stadium/video/'+fileName+'.mp4</a></p>'+
      '<p style="margin-top:2cqw">The Classroom package contains all the films. Extract it before starting the show.</p>'+
      '<div class="actions"><div class="answer">Press R to retry or C for the chapter list.</div>'+
      '<button class="launch" data-action="next">Continue</button></div></section>'
    status()
  }
  const play=()=>{
    if(!v.hidden){
      if(v.ended)v.currentTime=0
      v.play().catch(e=>{
        if(!v.hidden&&e.name!=='AbortError')note('Press Space to play the clip or open the MP4 in a video player.',3500)
      })
    }
  }
  const choose=(value)=>{
    const key=events[current]?.pick
    if(!key)return
    let option=document.querySelector('[data-option="'+value+'"]')
    if(!option)return
    choices[key]=value
    document.querySelectorAll('[data-option]').forEach(x=>x.setAttribute('aria-pressed',String(+x.dataset.option===value)))
    const reply=$('answer')
    if(reply)reply.textContent=events[current].choices[value-1]+' gets the vote.'
  }
  // Leave the navigation bar outside the fitted copy. Embedded typefaces normally
  // fit at 1:1, but a browser can substitute a wider font or enforce a minimum size.
  function fitPage(){
    if(!screen.querySelector||!window.ResizeObserver)return
    const section=screen.querySelector('.stage')
    if(!section)return
    const actions=section.querySelector('.actions')
    let copy=section.querySelector('.homecopy')
    if(actions){
      copy=document.createElement('div')
      copy.className='stage-copy'
      while(section.firstChild!==actions)copy.appendChild(section.firstChild)
      section.insertBefore(copy,actions)
    }
    if(!copy)return
    function measure(){
      if(!copy.isConnected||!copy.offsetHeight)return
      const height=actions?actions.offsetTop-copy.offsetTop-.013*section.clientWidth:
         section.clientHeight-.05*section.clientWidth
      const x=Math.min(1,copy.clientWidth/Math.max(copy.scrollWidth,1))
      const scale=Math.min(x,height/copy.offsetHeight)
      copy.style.transform=scale<.999?'scale('+Math.max(.1,scale)+')':''
    }
    const listener=new window.ResizeObserver(measure)
    listener.observe(section)
    listener.observe(copy)
    if(actions)listener.observe(actions)
    measure()
    document.fonts?.ready.then(measure)
    return ()=>listener.disconnect()
  }
  function go(id,remember=true,playVideo=true){
    if(!events[id])return
    if(dialog.open){
      keepPlaying=false
      dialog.close()
    }
    if(dispose){dispose();dispose=null}
    if(remember&&current!==id)history.push([current,route,mode])
    current=id
    free=!route.includes(id)
    if(id==='start'){
      history=[]
      free=false
      mode='show'
      route=order
      begun=0
    }
    hud.hidden=id==='start'
    hud.classList.remove('on')
    hud.classList.add('off')
    banner.hidden=true
    screen.setAttribute('data-current',id)
    const film=events[id].movie
    v.pause()
    v.removeAttribute('src')
    fileName=''
    screen.replaceChildren()
    screen.hidden=!!film
    v.hidden=!film
    if(film){
      fileName=branch(film)
      if(!window.OLYMPICS.clips.includes(fileName)){
        unavailable()
      }else{
        v.src='../stadium/video/'+fileName+'.mp4'
        control.value=0
        if(playVideo)play()
      }
    }else{
      screen.innerHTML=pages[id]()
      const unwind=wire(id,choose)
      const clear=fitPage()
      dispose=()=>{ unwind?.(); clear?.() }
      if(events[id].pick && choices[events[id].pick])choose(choices[events[id].pick])
    }
    document.title=events[id].title+' · The Impossible Olympics'
    status()
    if(document.activeElement instanceof HTMLButtonElement)document.activeElement.blur()
  }
  function start(which){
    route=which==='cup'?cup:order
    mode=which
    free=false
    history=[]
    begun=Date.now()
    Object.keys(choices).forEach(k=>choices[k]=0)
    go(route[0])
  }
  const next=()=>{
    if(current==='start')return start('show')
    if(free || place()<0)return menu()
    if(current==='vote'&&!choices.vote)return note('Choose the first surface with 1 or 2.')
    if(place()===route.length-1)return go('start')
    go(route[place()+1])
  }
  const previous=()=>{
    if(!history.length)go('start')
    else {
      const [last,oldRoute,oldMode]=history.pop()
      mode=oldMode
      route=oldRoute
      go(last,false,false)
    }
  }
  function showDialog(title,body,kind){
    if(!dialog.open)keepPlaying=!v.hidden&&!v.paused
    v.pause()
    dialog.innerHTML='<button class="close" data-action="close">Close</button><h2 id="dialog-title">'+title+'</h2>'+body
    dialog.dataset.kind=kind
    if(!dialog.open)dialog.showModal()
    dialog.scrollTop=0
  }
  function menu(){
    let list=order.map(x=>[x,events[x].title])
    const extras=Object.keys(events).filter(k=>!order.includes(k)&&k!=='start')
    let code='<div class="menu-grid">'+list.concat(extras.map(k=>[k,events[k].title])).map(([id,title],i)=>
      '<button data-go="'+id+'" class="'+(id===current?'current':'')+'"><em>'+
      (i<list.length?String(i+1).padStart(2,'0'):'+')+'</em>'+title+'</button>').join('')+'</div>'
    code+='<footer><button data-action="show">Start presentation</button><button data-action="cup">Run the Cup</button><button data-action="help">Keys</button><button data-action="home">Home</button></footer>'
    showDialog('Choose a chapter',code,'menu')
  }
  function notes(){
    const text=window.NOTES[current]||[]
    let summary='<div class="timing">'+(text[0]||"Optional demonstration")
    if(begun)summary+='&emsp;Elapsed '+format((Date.now()-begun)/1000)
    summary+='</div><p class="note">'+(text[1]||"Play the clip. Use Chapters to select another race.")+'</p>'
    if(text[2])summary+='<p class="source">'+text[2]+'</p>'
    summary+='<footer><button data-action="menu">All chapters</button><button data-action="close">Return</button></footer>'
    showDialog(events[current].title,summary,'notes')
  }
  function help(){
    const keys='<b>Right or Enter</b> advances. <b>Left</b> goes back. <b>Space</b> plays or pauses a clip.<br>'+
      '<b>1 to 4</b> record a class prediction. Choose a Medley order before the final.<br>'+
      '<b>C</b> shows chapters. <b>N</b> shows speaker notes on this screen. <b>H</b> opens help.<br>'+
      '<b>F</b> toggles fullscreen. <b>M</b> mutes. <b>R</b> restarts the current chapter.<br>'+
      '<b>Home</b> returns to the opening. <b>Esc</b> closes the current dialog.<br>'+
      'A clip holds at its last frame. Move the pointer to show the player controls.'
    showDialog('Classroom controls','<div class="keylist">'+keys+'</div><footer><button data-action="menu">Chapters</button><button data-action="close">Return</button></footer>','help')
  }
  const commands={
    home:()=>go('start'),show:()=>start('show'),cup:()=>start('cup'),menu,notes,help,
    next,previous,full,close:()=>dialog.close(),
    mute:()=>{v.muted=!v.muted;status();note(v.muted?'Sound off':'Sound on',1100)},
    pause:()=>{if(v.hidden)next();else if(v.paused)play();else v.pause()},
    restart:()=>go(current,false)
  }
  studio.addEventListener('click',e=>{
    const item=e.target.closest('button')
    if(!item){
      if(e.target===v)commands.pause()
      return
    }
    item.blur()
    if(item.dataset.action)commands[item.dataset.action]?.()
    if(item.dataset.option)choose(+item.dataset.option)
    if(item.dataset.go){
      const id=item.dataset.go
      if(order.includes(id) && !route.includes(id)){
        history.push([current,route,mode])
        route=order
        mode='show'
        go(id==='finale'&&!choices.vote?'vote':id,false)
        return
      }
      if(id==='finale'&&!choices.vote)go('vote')
      else go(id)
    }
  })
  dialog.addEventListener('close',()=>{
    if(keepPlaying&&!v.hidden)play()
    keepPlaying=false
  })
  v.addEventListener('timeupdate',()=>{
    if(!v.hidden&&v.duration){
      control.max=v.duration
      control.value=v.currentTime
      status()
    }
  })
  v.addEventListener('loadedmetadata',status)
  v.addEventListener('play',status)
  v.addEventListener('pause',status)
  v.addEventListener('error',()=>{
    if(!v.hidden && v.error && v.currentSrc?.endsWith('/'+fileName+'.mp4'))unavailable()
  })
  v.addEventListener('ended',()=>{
    status()
    expose()
  })
  control.addEventListener('input',()=>{v.currentTime=+control.value})
  control.addEventListener('change',()=>control.blur())
  studio.addEventListener('pointermove',expose)
  window.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.repeat)return
    const k=e.key.toLowerCase()
    if(dialog.open){
      if(['n','h','c'].includes(k))dialog.close()
      return
    }
    if(document.activeElement?.type==='range'&&['arrowleft','arrowright'].includes(k))return
    if(document.activeElement instanceof HTMLButtonElement && [' ','enter'].includes(k))return
    if(/^[1234]$/.test(k)){choose(+k);return}
    const map={arrowright:'next',arrowleft:'previous',enter:'next',' ':'pause',pageup:'previous',
       pagedown:'next',n:'notes',m:'mute',f:'full',r:'restart',h:'help','?':'help',c:'menu',home:'home'}
    if(map[k]){e.preventDefault();commands[map[k]]()}
  })
  go('start',false)
})()

