/* Make the offline presenter sheet from the actual captions and encoded durations. */
'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const root=path.resolve(__dirname,'..')
const classroom=path.join(root,'classroom')
const rehearsal=process.argv.includes('--development')
global.window={}
for(const k of ['facts','notes','events'])require(path.join(classroom,k+'.js'))
const { order, events }=window.RACE, tips=window.NOTES
const seconds=t=>t.split(':').map(Number).reduce((m,s)=>m*60+s,0)
const clipDuration=id=>{
  const file=path.join(root,'generated','media',id+'.json')
  if(rehearsal&&id==='stride'&&!fs.existsSync(file))return 31
  const x=JSON.parse(fs.readFileSync(file,'utf8'))
  assert.equal(x.frames/50,x.seconds)
  return x.seconds
}
let last=0,total=0,latest=0,film=0
const rows=[],scorecard=[]
const moves={
  camps:'1 Blitz, 2 Atlas, 3 Jolt. Take a show of hands.',
  practice:'Press Next change. Lanes 1 and 6 switch worlds.',
  choice:'Poll 1 to 4. Press the number before advancing.',
  vote:'Press 1 for Moon first or 2 for ice first, then Right.',
  finish:'Pause here for questions. C opens the evidence.'
}
for(const [i,id] of order.entries()){
  const [time,body,tip]=tips[id]
  const {movie,title}=events[id]
  const [a,b]=time.split('–').map(seconds)
  assert.equal(a,last)
  const slot=b-a,n=body.trim().split(/\s+/).length,wpm=n*60/slot
  const videos=movie?(movie==='branch'?['medley','reverse']:[movie]):[]
  const duration=videos.length?Math.max(...videos.map(clipDuration)):0
  assert.ok(duration<=slot-.6,id+' leaves less than 0.6 s to advance.')
  assert.ok(wpm<=145,'Pace too quick in '+id+': '+wpm)
  const k=String(i+1).padStart(2,'0')
  const cue=moves[id]||(movie?'Play '+duration.toFixed(1)+' s. Speak over the clip.':'')
  rows.push({id,k,title,body,tip:tip||'',time,cue,slot,seconds:duration,n,wpm:Math.round(wpm),videos})
  scorecard.push([k,id,time,slot,n,wpm.toFixed(1),duration,(slot-duration).toFixed(1)].join(','))
  last=b;total+=n;latest=Math.max(latest,wpm);film+=duration
}
assert.equal(last,860)
assert.equal(rows.length,23)
assert.equal(clipDuration('cup-ice'),clipDuration('cup-moon'))
const quick='Open index.html. Press F for fullscreen, then Enter to start. Right advances and Left returns. Space pauses a film. Each clip holds on its last frame. M mutes. N shows the notes on the projector. C opens chapters. Press H for help.'
const fallback='For a shorter talk, skip the bonus heat and go straight to the practice tape. If video playback fails, open stadium/video/cup-moon.mp4 or cup-ice.mp4 in a video player. Either cut lasts 2 min 7.8 s and contains all five scored heats.'
const timebox='Allow 14 min 20 s for the show and 40 s for questions. Start the timer on the first film. Film time is included. Advance manually. The audience chooses the order of two changes in the Medley. Both endings use the same trained trio and start.'
const note='Run from the extracted folder, keeping classroom, stadium and generated together. From START_HERE.html, test picture and sound. Use printed notes to keep the ending a surprise.'
const qas=[
  ['Was the learning budget fair?', 'We matched the transition budget and the first rollout. PPO had more optimizer work. The extra tests varied the number of passes and tried a faster update cycle for one-step actor–critic. This comparison supports the recipe at this budget.'],
  ['Why can PPO use a command the motor cannot deliver?', 'PPO samples a six-dimensional Gaussian. It evaluates the density of that draw. The environment maps every request to a legal command. The second clip changes the incentive. Press C and open Try the PPO clipping rule.'],
  ['Why two racing clocks?', 'The matched-exposure study uses 12.8 seconds. Separate Live policies train with a 20-second clock. The 40–100 second options are longer simulations with a rescaled clock. They extrapolate beyond training.'],
  ['Is a positive switching term enough to win?', 'No. A general deficit can shrink while remaining negative. Compare actual finish distances before interpreting changes in the gap.'],
  ['Why include the race in reverse?', 'Each pair of changing tracks supplies exactly one Earth and one altered setting at every time. That matches fixed Earth plus fixed altered. A temporary restoration can be easier than a temporary loss.'],
  ['Did equal practice mean identical trajectories?', 'Only the physical setting counts match. Different actions and physics change later poses, rewards and observations. The handoff comparisons hold the complete incoming simulator state fixed.'],
  ['What is independent?', 'Training pairs are the units. Each shares reset conditions and sampling streams within the pair. Extra races and branches increase coverage without creating new trained policies.'],
  ['What would count as recovery?', 'Use the difference from the instant of restoration to two seconds later. A cumulative lead already includes everything that happened earlier. Open The first two seconds back.'],
  ['What can the biped result establish?', 'One walker met the gait goal on 493 of 500 further starts. None of eight new training runs reached 95 per 100. Alternating supported leads are a proxy for gait quality.']
]
const links=r=>r.videos.map(v=>'['+v+'](../stadium/video/'+v+'.mp4)').join(' or ')
let md='# The Impossible Olympics\n\n## Presenter guide\n\n'+[timebox,quick,note,fallback].join('\n\n')+
'\n\n| Time | Chapter | Cue |\n|---|---|---|\n'+rows.map(r=>'| '+r.time+' | '+r.k+' · '+r.title+' | '+r.cue+' |').join('\n')+'\n\n## Speaker notes\n'
for(const r of rows){
 md+='\n### '+r.time+' · '+r.title+'\n\n'+r.body+'\n'
 if(r.tip)md+='\n*'+r.tip+'*\n'
 if(r.videos.length)md+='\nFilm '+links(r)+'\n'
}
md+='\n## Questions from the audience\n\n'+qas.map(([q,a])=>'**'+q+'** '+a).join('\n\n')
md+='\n\n## Optional chapters\n\n'+Object.keys(events).filter(id=>!['start',...order].includes(id)).map(id=>'**'+events[id].title+'** — '+tips[id][1]+
  (events[id].movie?' ['+events[id].title+'](../stadium/video/'+events[id].movie+'.mp4)':'')).join('\n\n')+'\n'
const std=path.join(root,'generated','chapters')
fs.mkdirSync(std,{recursive:true})
fs.writeFileSync(path.join(std,'timing.csv'),'number,id,clock,budget,words,words_per_min,film_seconds,other_seconds\n'+scorecard.join('\n')+'\n')
fs.writeFileSync(path.join(std,'notes.json'),JSON.stringify({quick,timebox,note,fallback,rows,qas},null,2))
fs.writeFileSync(path.join(rehearsal?std:classroom,'SPEAKER.md'),md)
console.log('Scheduled',last,'seconds, including',film.toFixed(1),'s of video.',total,'words. Peak rate',latest.toFixed(1),'wpm. Rehearsal:',rehearsal)

