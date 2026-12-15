/* Local preflight. Only the training preview has a visible, unmuted video element. */
"use strict";
(() => {
  const $ = id => document.getElementById(id)
  const reels = window.OLYMPICS?.reels || {}
  const clips = Object.entries(reels)
  const status = (id,text,state='') => {
    $(id).textContent=text
    $(id).dataset.state=state
  }
  const button = $('begin')
  if (clips.length!==18 || !reels.growth) {
    status('health','The film list is missing. Extract the Classroom archive again.','error')
    return
  }
  const rows=clips.map(([name,clip])=>{
    const li=document.createElement('li')
    const link=document.createElement('a'), outcome=document.createElement('span')
    link.href=clip.path
    link.textContent=name+'.mp4'
    outcome.textContent='Waiting'
    li.append(link,outcome)
    $('list').append(li)
    return {clip,outcome}
  })
  function inspect({path,seconds}) {
    return new Promise(resolve=>{
      const v=document.createElement('video')
      const release=reason=>{
        clearTimeout(clock)
        v.onloadedmetadata=v.onseeked=v.onerror=null
        v.removeAttribute('src')
        v.load()
        resolve(reason)
      }
      const clock=setTimeout(()=>release('Timed out'),8000)
      v.preload='auto'
      v.playsInline=true
      v.muted=true
      v.onerror=()=>release('Cannot open')
      v.onloadedmetadata=()=>{
        if(v.videoWidth!==1920 || v.videoHeight!==1080 || !Number.isFinite(v.duration) ||
           Math.abs(v.duration-seconds)>.1)return release('Wrong size or duration')
        // Seek on a detached, silent element. The finish should never be projected.
        v.currentTime=seconds-.4
      }
      v.onseeked=()=>release((v.readyState>=2 && Math.abs(v.currentTime-seconds+.4)<.20)?'':'Seek failed')
      v.src=path
      v.load()
    })
  }
  function preview() {
    const v=$('sample')
    status('audio','Check the sound in the room while the orange runner moves.')
    return new Promise(resolve=>{
      let finished=false
      function stop(ok) {
        if(finished)return
        finished=true
        clearTimeout(clock)
        v.ontimeupdate=v.onerror=null
        v.pause()
        if(ok)status('audio','Sample played. If the stadium was silent, check the room speakers.')
        else status('audio','The sample did not play. Try the film directly in your video player.','error')
        resolve(ok)
      }
      const clock=setTimeout(()=>stop(false),14000)
      v.muted=false
      v.volume=.46
      v.onerror=()=>stop(false)
      v.ontimeupdate=()=>{if(v.currentTime>=6)stop(true)}
      v.src=reels.growth.path
      v.load()
      v.play().catch(()=>stop(false))
    })
  }
  button.onclick=async()=>{
    if(button.disabled)return
    button.disabled=true
    button.textContent='Checking films…'
    let done=0, problems=0, next=0
    $('meter').value=0
    $('details').open=false
    for(const {outcome} of rows) {
      outcome.textContent='Waiting'
      outcome.dataset.state=''
    }
    status('health','Checking 18 films')
    status('detail','Keep this tab open. The last frames are checked in the background.')
    async function worker(){
      while(next<rows.length){
        const {clip,outcome}=rows[next++]
        outcome.textContent='Checking'
        const error=await inspect(clip)
        if(error)problems++
        outcome.textContent=error||'Checked'
        outcome.dataset.state=error?'error':'ok'
        $('meter').value=++done
      }
    }
    try {
      const [started]=await Promise.all([preview(),worker(),worker()])
      if(!problems && started) {
        status('health','All 18 film checks passed','ok')
        status('detail','If you saw and heard the sample, open the show. Press F for fullscreen, then Enter to start.')
      } else {
        status('health',problems?('Film checks passed for '+(18-problems)+' of 18'):'Check the training preview','error')
        status('detail','Open an affected file below or try another player. Missing files are in the Classroom archive.')
        $('details').open=true
      }
    } catch {
      status('health','Playback check interrupted. Try a local video player.','error')
    } finally {
      button.disabled=false
      button.textContent='Test again'
    }
  }
  button.disabled=false
})()
