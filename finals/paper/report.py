"""Generate the course report from the frozen results, preserving native Word objects."""
import json
from findings import (pick, overview, component_results, mc_result, replication, confirmation,
                      walker_result, grip_result, load_json)
from layout import Paper,ROOT
from bibliography import ORDER
from readouts import read,get,one,mean,f,span,lines,fixed


def opening(w,ready):
    w.h('The Impossible Olympics',first=True)
    w.p('*Does practising sudden changes in physics make a faster runner?*')
    w.p('Three simulated athletes race for 12.8 seconds. Mid-race, the ground can turn to ice. Atlas has trained on ice. Jolt has trained through the moment it turns slippery. Both had exactly as much ice underfoot. Which experience matters more?')
    w.image('generated/media/medley-632.jpg','The Medley, 8.14 s. Independent simulations share a clock and a metre scale. The scoreboard shows one filmed heat.',
            'Blitz leads Atlas and Jolt across a frozen stadium during the Medley.')
    w.sub('Results in brief')
    w.p('In eight training pairs, Jolt finished *2.24 m behind Atlas* on average when physics changed from Earth. After balancing both directions and accounting for fixed-track speed, Jolt gained 0.96 m. Only four pairs gained. In 16 new pairs the mean gain was −0.46 m. Neither test supports a reliable advantage.')
    w.p('In the first study, the change narrowed Jolt’s deficit by 1.26 m from common states. Its incoming states cost it 0.30 m of that gain. In a separate four-method comparison, proximal policy optimization (PPO) led on every training seed at the same sample budget.')
    if ready:
        w.p(overview())

    w.h('Why the instant of change matters')
    w.p('A robot might run quickly on both dry ground and ice, yet fall when its planted foot loses traction. Does experiencing that transition in training justify giving up uninterrupted practice?')
    w.sub('The closest comparisons')
    w.p('Mráz and Biedenkapp vary conditions within training episodes, then evaluate on a set of fixed conditions. That design asks whether practising change improves performance in a new, stable setting. A policy could excel there and still lose its footing when the ground changes during a race.','contexts')
    w.p('Feng and colleagues already study change during evaluation, including a continuously varying reward weight in Half-Cheetah-v3. Their question concerns adaptation to non-stationarity. Here we keep the reward fixed and change physical parameters abruptly. The contribution is an experimental comparison with matched exposure and controller exchanges.','feng')
    w.sub('Three questions with different answers')
    w.p('*1. Who travels farther?* Compare the two training schedules on identical races starting on Earth. A faster runner can win even after losing more speed at the switch.')
    w.p('*2. What part of the gap is specific to switching?* Add reverse races, then compare each pair of changing tracks with two fixed tracks that jointly provide the same physics at every instant.')
    w.p('*3. What does the runner bring to the switch?* Give both controllers each athlete’s exact body state. Branch again to ask how far each would have gone if the world had stayed the same.')
    w.p('The stadium makes these comparisons visible. A separate two-legged task asks whether finishing reliably also means using both legs.')

    w.h('The race as a decision problem')
    w.p('Each runner uses a separate planar HalfCheetah-v5 with standard random resets. A race lasts 256 decisions, even after a fall. MuJoCo holds each action for five 0.01 s steps.','gym')
    w.table('The 21 values available before each action.',
            ['Inputs','Count','Representation'],
            [['Pose',8,'Height, pitch and six joint angles'],
             ['Velocity',9,'Two linear rates ÷ 10, seven angular rates ÷ 20'],
             ['Physics',3,'Gravity, grip and rear-drive multipliers, less one'],
             ['Clock',1,'Fraction of the 256 decisions remaining']],
            [19,12,69],right=[1])
    w.p('Body positions, velocities, a schedule and a clock define the simulator state. We disable solver warm starts. Translation on a flat track leaves dynamics and reward unchanged, so the policy omits horizontal position. It sees the current physics but cannot see the schedule or other lanes.')
    w.p('The actor learns six Gaussian means for the front and rear thigh, shin and foot motors. Samples are conditionally independent, with six learned state-independent noise scales. Commands are clipped to [−1, 1] before scaling rear drive. Races use clipped means.','acml')
    w.sub('Why reward each metre equally?')
    w.equation('r_{t} = x_{t+1} − x_{t}          γ = 1          G_{0} = x_{256} − x_{0}')
    w.p('We maximize expected displacement. The sum cancels every intermediate position. Terminal value is zero. Each metre earns the same reward, even upside down.')

    w.h('Equal exposure at every training decision')
    w.p('One training round collects six parallel races, or 1,536 decisions. Blitz always trains on Earth. Atlas and Jolt start with the same random permutation of three Earth lanes and one lane in each altered world. Atlas holds each assignment for the entire round.')
    w.table('Only the named quantity changes from its usual value.',
            ['World','Symbol','Change applied before the next action'],
            [['Earth','E','Standard model'],
             ['Moon Bounce','M','Vertical gravity × 0.40'],
             ['Butter Track','B','Sliding friction × 0.25 on all geometries'],
             ['Sleepy Leg','S','All three rear motor commands × 0.35']],
            [25,15,60],right=[])
    w.sub('How Jolt practises surprises')
    w.p('At each of 255 boundaries, randomly pair each current Earth lane with a different altered lane. Each of the three pairs independently swaps its physical settings with probability 2/255. Bodies, joint speeds and clocks stay in their own lanes. The switches take effect before the next observation. A lane expects two changes per race, with some races seeing none.')
    w.p('Every swap preserves the counts. An Earth lane has probability 2/(3 × 255) of moving to any particular altered world. An altered lane can only switch back to Earth. Thus the current world suffices for a single lane’s marginal training transition. Lanes in a round remain dependent. In the scheduled evaluation races the next change is hidden. We test the same policy without giving it that information.')
    w.sub('What the match guarantees')
    j=get('training',stage='study',camp='Jolt')
    assert len(j)==8
    changes=[int(row['changes']) for row in j]
    w.p('Every Atlas or Jolt policy saw 786,432 Earth decisions and 262,144 in each altered world during 1,024 rounds. Jolt experienced '+format(min(changes),',')+' to '+format(max(changes),',')+' lane changes per training run. Reset states, initial networks and initial lane assignments matched within each pair. The visited poses and stresses on the body were free to diverge.')
    w.p('All gauge weights start at zero in the first layer and remain trainable. Blitz always sees zero gauge inputs, so its direct gauge response stays exactly zero.')

    w.h('Why PPO fits this race')
    w.p('Five torque levels per motor already imply 15,625 joint settings. A Gaussian actor can coordinate the motors without a menu. A critic estimates the metres still to come. PPO uses clipping and generalized advantage estimation (GAE).','course')
    w.sub('Credit for a single action')
    w.p('Compute temporal-difference errors δ with the old critic. For GAE, work backward from zero terminal value and advantage, with γ = 1 and λ = 0.95.','gae')
    w.equation('δ_{t} = r_{t} + V_{t+1} − V_{t}          A_{t} = δ_{t} + 0.95 A_{t+1}')
    w.p('In an archived training rollout, Atlas and Jolt took identical actions through decision 37. At decision 22 both earned 0.02637 m. Their value estimates went from −0.00471 to 0.15770 m, so both errors were +0.18877 m. Jolt returned to Earth at 38 while Atlas stayed in low gravity.')
    w.p('At decision 23 the two advantages were −0.25340 and −0.18491. Substitution at 22 yields *−0.05195 for Atlas and +0.01311 for Jolt*. Sampled futures can reverse the signal even for identical actions.')
    w.sub('Two kinds of clipping')
    w.p('Divide the new joint density of the raw action by its old density to get ρ. Fit the critic to the old value plus advantage. PPO maximizes this term on average.','ppo')
    w.equation('min(ρ A, clip(ρ, 1 − ε, 1 + ε) A)')
    w.p('One motor received 1. PPO used the raw draw of 1.442. Jolt’s updated ratio was 1.377. With ε = 0.2 the objective flattens above 1.2 for a positive advantage and below 0.8 for a negative one. Ratios can cross either threshold.')


    w.h('Two tuning decisions, made on separate data')
    w.p('The race experiment needs one setting for both training schedules. The algorithm comparison asks how well each method can do under Jolt’s schedule. Each search used two tuning seeds and eight validation starts. Each score gives half its weight to the mean of four fixed tracks and half to the mean of six switching tracks.')
    w.sub('A common setting for the race')
    grid=sorted(read('evidence/grid/summary.csv'),key=lambda r:r['setting'])
    nexts={r['setting']:r for r in read('evidence/advance/summary.csv')}
    w.table('Mean validation distance over Atlas and Jolt, in metres.',
            ['Adam rate','Clip width ε','256 rounds','512 rounds'],
            [[r['rate'],r['width'],f(r['score']),f(nexts[r['setting']]['score']) if r['setting'] in nexts else '—'] for r in grid],
            [23,23,27,27])
    w.p('Only the two leading settings continued, keeping optimizer and sampling state. The 7.76 m gap between them shrank to 1.05 m. We locked rate 0.0003 and width 0.2 for all 24 new race policies. Every policy entered at round 1,024, including those that had run faster earlier.')
    w.sub('Four methods with four chances each')
    w.p('The separate Jolt search used the same PPO grid. Each other method tried rates 0.0001, 0.0003, 0.001 and 0.003 for 256 rounds. Both Monte Carlo methods selected the top of that range, leaving their optimum uncertain. One-step actor–critic selected 0.0003. PPO selected 0.0003 and width 0.1.')
    w.p('All used separate actor and critic networks with two 64-unit tanh layers. The plain Monte Carlo policy ignored the critic. Adam used ε = 0.00001, a gradient norm limit of 0.5 and a value loss weight of 0.5 where applicable. No entropy bonus or advantage normalization was active. PPO used ten passes of twelve minibatches of 128. We checked effective settings against the library at runtime.','sb')

    w.h('Four ways to learn from the same budget')
    w.p('Five fresh training seeds each supplied the same initial actor, resets and physical schedules to four learners. At every checkpoint each learned policy ran on ten starts and ten scripts. Final scores use 786,432 training decisions per learner.')
    w.chart('Mean distance in metres against training rounds. Each marker averages five independently trained policies per method.',
            'PPO passes 16 m by round 128 and reaches 40.68 m. No other method averages 10 m at the endpoint.',
            lines('algorithm_summary','method',{'MC':'REINFORCE','Baseline':'With baseline','TD':'One-step TD','PPO':'PPO'}),
            ['BB5302','096C99','833F9F','03765A'],2.32,[(0,512,64),(-5,45,10)])
    desc={'MC':'Return from this step','Baseline':'Return minus value','TD':'One-step TD error','PPO':'GAE and ratio clipping'}
    names=['REINFORCE','With baseline','Actor–critic','PPO']
    rows=[]
    for name,m in zip(names,desc):
        r=one('algorithm_spread',method=m,metric='score')
        rows.append([name,desc[m],f(r['mean']),span(r)])
    w.table('Score at round 512 in metres. Ranges span training seeds.',
            ['Method','Actor signal','Mean','Range'],rows,[24,34,13,29],right=[2,3])
    w.p('PPO beat each alternative on all five matched seeds. Its 120 optimizer steps per round gave it more chances to fit each batch. The others used one full-batch gradient of log density times the detached signal. The baseline critic fitted returns and the TD critic fitted one-step targets.')
    w.p('A separate retuned TD variant updated on 12 fresh samples at a time, giving 128 updates per round. It averaged −0.75 m. Frequency alone did not close the gap. Batch size and target freshness changed too.')



def middle(w,ready):
    w.h('How much exploration helped?')
    w.p('At a fixed observation a deterministic policy always issues the same command. With very large noise, many distinct samples hit the same motor limit. We varied the six initial log standard deviations together, using −1.5, −0.5 and 0. The means and critic started identically within each of the five PPO comparison seeds. All noise scales remained trainable.')
    rows=[]
    for r,dev in zip(read('noise'),['0.223','0.607','1.000']):
        sat=100*float(r['sat_early'])
        rows.append([dev,('<0.01' if sat<.01 else f(sat))+'%',f(r['late'],3),f(r['sampled']),f(r['deterministic'])])
    w.table('Initial spread, motor saturation in rounds 1–32, learned spread in the last 32 rounds and race distance at round 512.',
            ['Initial σ','Saturation','Final σ','Sampled (m)','Mean action (m)'],rows,[16,19,15,23,27])
    w.p('The middle setting learned the fastest policy on average. It kept substantial noise late in training. Exploiting that policy by using its bounded mean at race time gained *5.19 m* over continuing to sample, using unrounded scores. Each start and script used one fixed noise sequence across treatments. This comparison does not identify an optimal noise schedule.')
    w.sub('Why a better baseline need not win')
    w.p('A state-only baseline leaves the expected policy gradient unchanged because the expected gradient of log probability is zero at a fixed state. It can still change the variability of the sampled gradient.')
    w.p('We froze each Monte Carlo baseline learner at three checkpoints. For 32 fresh batches per checkpoint, we computed the actor gradient on exactly the same actions with and without subtracting the critic. We summed component variances before gradient clipping and averaged the within-seed ratios.')
    w.p('The ratios were 1.042 at initialization, 0.327 at round 128 and 0.238 at round 512. Subtraction reduced late variance by about 76%. That benefit for a fixed policy coexisted with a lower final mean distance in the separate training comparison.')

    w.h('Which PPO settings mattered?')
    w.p('The four-method comparison changes both the gradient estimate and the amount of optimization. Holding the PPO learning rate and training budget fixed, we changed one setting at a time. All five seeds shared their original first rollout with the reference. None of these runs could change the settings used in the race study.')
    if ready:
        component_results(w)
    w.sub('Giving Monte Carlo a wider search')
    w.p('After seeing both Monte Carlo winners at the top of the original grid, we added rates 0.006, 0.01 and 0.03. The same tuning data determined each method’s best of seven rates. We froze both choices and kept the comparison PPO setting. We then trained all three from scratch on five new matched seeds and evaluated on twelve new starts.')
    if ready:
        mc_result(w)
    w.p('Simulation budgets measure experience. Processor time measures a different cost. In the original four-method test, PPO used 448 CPU seconds per training run on average. The other methods used 185–192 seconds. These timings depend on the implementation and machine.')

    w.h('Who won the surprise races?')
    w.p('For each of eight training seeds, we tested one Blitz, one Atlas and one Jolt. Each policy faced 16 previously unused starts and 16 scripts per start. The 6,144 resulting races share policies and starts. We average over starts and altered worlds within a training trio before comparing the eight independent estimates.')
    w.p('Write E for Earth and X for any one altered world. In EXE, action a first encounters X and action b returns to E. We balanced earlier and later choices of a (48–88) and b (144–184). The primary gap P is Jolt’s distance minus Atlas’s in EXE.')
    keys=['Blitz','Atlas','Jolt','P','T']
    rows=[[r['seed']]+[f(r[k],2,k in ('P','T')) for k in keys] for r in read('paired')]
    rows.append(['*Mean*']+['*'+f(one('headline',metric=k)['mean'],2,k in ('P','T'))+'*' for k in keys])
    w.table('Earth-start surprise races, in metres. T includes reverse and fixed races, as defined on the next page.',
            ['Seed','Blitz','Atlas','Jolt','Gap P','Gain T'],rows,[16,16,16,16,18,18])
    w.sub('The winning schedule changed with the seed')
    w.p('Jolt led Atlas in three pairs. The mean was −2.24 m and the median −6.29 m. Leaving out each pair in turn put the mean between −5.64 and +0.01 m. The wide range makes the size and even the sign uncertain.')
    w.p('Blitz averaged 56.44 m despite seeing only Earth in training. Its Earth advantage can carry into a surprise race. Blitz has a different exposure budget, so only Atlas versus Jolt tests the effect of practice order.')

    w.h('Separating general speed from switching')
    w.p('Add XEX, where Earth temporarily replaces the altered world. At every decision EXE and XEX together contain one Earth and one X. EEE and XXX have exactly the same joint exposure. The two pairs also match their starting and ending worlds. Only the order differs.')
    w.p('Let Δ be Jolt minus Atlas in metres on the indicated track. Average both changing races to get W and both fixed races to get G. Subtract to find the switching-specific gain T.')
    w.equation('W = [Δ(EXE) + Δ(XEX)] / 2       G = [Δ(EEE) + Δ(XXX)] / 2')
    w.equation('T_{E} = Δ(EXE) − Δ(EEE)          T_{X} = Δ(XEX) − Δ(XXX)')
    w.equation('T = W − G = (T_{E} + T_{X}) / 2')
    def result(e,k,cut='finish'):
        return one('contrasts',event=e,metric=k,cut=cut)
    rows=[]
    for event in ['Moon','Butter','Sleepy','All']:
        rows.append([event]+[f(result(event,k)['mean'],2,True) for k in ('W','G','TE','TX','T')]+[result(event,'T')['positive']+'/8'])
    w.table('Paired gaps (m). The last column counts positive T values.',
            ['Event','W','G','T_{E}','T_{X}','T','Positive'],rows,[18,13,13,13,13,13,17])
    w.p('The changing gap was −1.87 m and the fixed gap −2.83 m. Jolt lost less ground on changing tracks. The gain of 0.96 m is close to our one-metre practical reference, the length of the torso axis. The median was −0.007 m. Leaving out pair 40091, the largest gain, reduced T to 0.35 m. For Butter alone this changed +0.64 m to −0.72 m. We retained the pair. Its Atlas often ran upside down.')
    w.sub('A clue in the reverse race')
    w.p('All eight pairs gained on Sleepy Leg when we averaged directions. Most of that gain came from *restoring* full drive temporarily to a weak runner. In the Earth-start race Jolt gained just 0.46 m relative to Earth and still finished 2.00 m behind Atlas. This event stood out after inspection, so we tested it again on fresh pairs.')

    w.h('Switch the controller, keep the body')
    w.p('Just before action a, save each donor’s integration state and clock. Restore the same snapshot for each of two controllers and two futures. In one future the original world stays. In the other it changes until b. Recompute the gauges before letting the receiving controller act. Both donors count equally, including falls.')
    rows=[]
    for d in 'AJ':
        for c in 'AJ':
            cells=get('cells',event='All',donor=d,controller=c)
            assert len(cells)==2
            rows.append([{'A':'Atlas','J':'Jolt'}[d],{'A':'Atlas','J':'Jolt'}[c]]+
                        [f(mean(cells,k),3) for k in ('stay','change','difference')])
    w.table('Remaining metres, averaged over directions. F is change minus stay for the same donor d and controller c.',
            ['Donor','Controller','Stay','Change','F_{dc}'],rows,[18,25,18,20,19],right=[2,3,4])
    w.p('The shared prefix cancels, so F_{JJ} − F_{AA} equals T. To move from AA to JJ, swap the controller first or the donor first. Average the two paths. The off-diagonal terms cancel when we add the contributions.')
    w.equation('C = [(F_{AJ} − F_{AA}) + (F_{JJ} − F_{JA})] / 2')
    w.equation('S = [(F_{JA} − F_{AA}) + (F_{JJ} − F_{AJ})] / 2')
    w.equation('C + S ≈ 1.2585 − 0.2965 = 0.9620 m')
    w.p('The controller contribution C was positive in seven pairs. With common starting states Jolt trailed by 4.24 m if conditions stayed fixed and by 2.98 m if they changed. That narrower deficit explains the positive C. The incoming states contributed −0.30 m on average.')
    w.p('The interaction (F_{JJ} − F_{JA}) − (F_{AJ} − F_{AA}) was −0.47 m. Averaging paths splits it equally by convention. It adds no third term. A controller may struggle with another gait. On unchanged tracks, keeping the original controller was worth 3.02 m on average. Posture, speed and contact remain entangled.')

    w.h('When did the gap change?')
    w.p('Forty actions span two seconds. Action a begins the change. Action b restores the original conditions. To measure only the next two seconds, we subtract the distance at b from the distance at b + 40 on each branch before computing the contrasts.')
    cuts=[('initial','a + 40'),('end_change','b'),('post','b + 40'),('recovery','Recovery alone'),('finish','Finish')]
    rows=[[name]+[f(result('All',k,cut)['mean'],3,True) for k in ('TE','TX','C','S','T')] for cut,name in cuts]
    w.table('Original eight pairs, in metres. Each time row is cumulative except for the recovery interval.',
            ['Time','T_{E}','T_{X}','C','S','T'],rows,[28,14,14,14,14,16])
    w.p('The first two seconds account for 0.12 m of the final T. The next two seconds after restoration add 0.41 m. The total reflects both transitions, including the motion each runner carried into the second switch.')
    w.sub('A fresh test of the Sleepy Leg result')
    w.p('Before any new pair trained, we set a practical requirement for the motor result. Mean T had to reach one metre and at least 12 of 16 estimates had to be positive. We kept the same settings and ran 32 new starts per pair. The original eight pairs stay separate. We also recomputed T directly from the four natural races.')
    if ready:
        replication(w)



def later(w,ready):
    w.h('Inside the filmed competition')
    w.p('The first training trio and five demonstration starts were fixed in advance. The Qualifier uses Earth. The next three heats temporarily change one physical quantity. The audience chooses which of Moon and ice comes first in the Medley. Earth comes first and last. Each of the four legs lasts 3.2 s.')
    filmed=read('stadium/measurements.csv')
    info=json.loads((ROOT/'stadium/cache/verified.json').read_text())
    names=['Qualifier','Moon Bounce','Butter Track','Sleepy Leg','Medley, Moon first','Medley, ice first']
    w.table('Filmed distances (m). Both endings share the same reset.',
            ['Heat','Blitz','Atlas','Jolt'],[[name]+[f(d,2) for d in info[str(i)]['metres']]
                                        for i,name in enumerate(names)],[40,20,20,20])
    w.p('Atlas beat Jolt by 7.72 cm on the Moon. Scoring 3, 2 and 1 points in each heat gave Atlas 12, Blitz 11 and Jolt 7 for either ending. Centimetre ties share occupied points and equal totals share gold. Across 768 combinations of trio, start and Medley, Blitz took or shared gold 65.6% of the time. These combinations reuse races.')
    w.sub('What changed underfoot')
    w.p('The Earth ghost starts in exactly the same state. In low gravity, Blitz’s longest flight during the intervention grew from 0.35 to 0.61 s. Atlas stayed at 0.35 s. In the ice interval, Atlas’s median absolute foot slip during contact rose from 0.93 to 1.70 m/s. Yet its mean forward speed barely changed, from 4.87 to 4.82 m/s.')
    w.p('At reduced rear drive, Atlas slowed from 5.20 to 3.46 m/s. In the Butter Track replay, a Jolt controller taking over Atlas’s body reached 57.19 m on ice and 54.16 m on dry ground. From Jolt’s own pose it reached 51.04 m on ice and 54.64 m on dry ground. The handoff pose mattered even with a fixed controller.')

    w.h('How far did the learning transfer?')
    w.chart('Distance in metres on the eight tuning starts against training rounds. Each point averages eight policies. These reused starts show the course of learning.',
            'Blitz leads the first part of training. The three mean distances are closer after 1,024 rounds.',
            lines('validation_curve','camp',{'Blitz':'Blitz','Atlas':'Atlas','Jolt':'Jolt'}),
            ['BF520B','0076A7','7E3BA9'],2.22,[(0,1024,128),(-5,50,10)])
    w.sub('Can the policies read the gauges?')
    w.p('On twelve new starts we hid the physical indicators while keeping the changes real. The same pose produced a different action at the first switch for Atlas and Jolt. Showing the true gauges added 1.87 and 0.47 m respectively on average. For Blitz every action matched. Hiding a learned input measures reliance on that input. Training without it could give a different answer.')
    w.sub('A public task with different scoring')
    w.p('Each frozen policy also ran ten new resets in unmodified HalfCheetah-v5. We rescaled its clock to 1,000 decisions. Return here sums forward speed minus control cost. Across eight training seeds the mean returns were 5,818 for Blitz, 4,160 for Atlas and 3,958 for Jolt. Atlas ranged from 1,353 to 6,658 across seed means.')
    w.p('Gao and colleagues report 4,067.5 ± 346.1 for PPO on this task and 3,796.7 ± 543.7 on Walker2d-v5. These are means ± two standard errors across ten seeds after one million decisions, using five final evaluations. Our race policies trained for 1,572,864 decisions with a different reward and horizon. We use the published numbers only to establish scale.','gao')

    w.h('Can the biped finish on two legs?')
    w.p('A separate Live event exposed a loophole. A policy could survive 20 seconds by hopping with both feet together. We kept finishing as the first objective and defined a stricter gait test before selecting the new runner.')
    w.sub('What counts as success')
    w.p('The target is 95 upright finishes in 100 starts. Each race lasts 2,500 actions of 0.008 s. Height outside (0.8, 2.0) m or pitch outside (−1, 1) radians ends the run, even on the last action. Falls keep their distance.')
    w.p('To pass the stricter test the walker must also travel 50 m, switch supported lead at least 20 times and switch at least four times in the last five seconds. A foot must lead by 10 cm and carry at least 10% of body weight while the other carries less. We count changes between qualifying samples. Our rule measures alternating support. It cannot certify natural motion.','stride')
    w.sub('The control problem')
    w.p('The actor sees eight positions, nine velocities clipped to ±10 and the remaining time fraction. Clipping hides extreme speeds. It controls six motors. The base reward is forward speed plus one per healthy decision minus 0.001 times the sum of squared commands. The discount is 0.99. PPO uses 2,048 decisions per round.')
    w.p('Our historical controllers include a whole-body hopper, an earlier alternating gait, one shared network applied once per leg and two partners that learn only the left leg while a frozen controller drives the right. The shared actor sees its own joints, torso and clock. Equal leg views produce equal mean actions up to numerical precision.')
    w.p('The standard Walker2d-v5 episode ends after at most 1,000 decisions, or eight seconds. One public PPO project reports 3,690.78 over five evaluations after roughly 1.4 million decisions. A 20-second finish asks more of balance.','walker prior')

    w.h('Why training longer was unreliable')
    w.p('At round 1,024, one walker passed all five screening races, averaging 68.75 m. At 1,536 it fell on all five. The last update can lose a gait. Five starts can also flatter a lucky checkpoint.')
    w.sub('Testing possible fixes')
    w.p('We crossed raw or scaled inputs with two rates (0.0001 and 0.0003) and two seeds. Prior work suggested normalization. We used fixed units, centring height at 1.2 m and dividing by 0.15 m, with separate scales for angles and speeds.','scale')
    w.p('We tested 0, 24 or 48 extra units for switching support after 25 cm of progress, with 15 cm of lead and 15% load for four samples. All arms observed last support, streak and progress. Rewards were scaled by 0.1.')
    w.p('A public recipe suggested longer rollouts. We crossed discounts of 0.99 and 0.999 with 8 × 256 or 4 × 512 decisions. We also continued two policies at rates from 0.00001 to 0.00006. The scaled parent received upright bonuses of one or three in separate runs.','public')
    w.sub('A separate selection process')
    w.p('We screened checkpoints on five starts every 32 or 64 rounds. On 30 new starts we tested the two best per run, ranking first by full gait goals and then by finishes and metres. Two continuations of one parent each passed 29 times. The best step-reward candidate passed 19 times.')
    if ready:
        confirmation(w)

    w.h('The 20-second finish test')
    if ready:
        walker_result(w)
    w.sub('The two feet had different friction')
    w.p('Live uses foot friction 0.9 on the right and 1.9 on the left. Walker2d-v5 uses 1.9 for both. With matching models and actions, positions matched exactly.','xml')
    if ready:
        grip_result(w)



def credit_result(w):
    def value(k,m):
        x=one('credit_spread',objective=k,group='overall',metric=m)
        assert int(x['n'])==8
        return x
    rows=[]
    for k,title in [('distance','Distance'),('effort','Effort cost'),('upright','Upright credit')]:
        rows.append([title]+[f(value(k,m)['mean']) for m in ['metres','score','inverted','drag']])
    baseline=one('credit_case',objective='distance')
    upright=one('credit_case',objective='upright')
    fixed('original reset',baseline['metres'],62.375)
    assert float(upright['inverted'])==0
    w.p('On the selected ice start the original run earned only '+f(baseline['score'])+' m under the upright rule. Training with that rule produced '+f(upright['metres'])+' m with no inversion. The fresh seeds gave a much smaller difference.')
    w.table('Eight fresh triplets. Credited metres use the upright rule for all three. Contact counts time on the head or torso.',
           ['Reward','Total (m)','Credited (m)','Inverted (s)','Contact (s)'],rows,[24,16,21,19,20])
    z=load_json('evidence/credit/verdict.json')
    g=value('upright','gap_score')
    fixed('upright gap',g['mean'],z['gain'])
    assert int(g['positive'])==z['positive']
    w.p('Against distance training, the new rule changed credited travel by *'+f(z['gain'],2,True)+' m*, with '+
        str(z['positive'])+' of eight pairs positive. Inverted time changed by '+f(z['inverted'],2,True)+
        ' s. This '+('met' if z['promising'] else 'missed')+
        ' our combined targets of one metre gained, six wins and 0.25 s less inversion. Tilt alone cannot define a natural stride.')


def live_result(w):
    final=load_json('live/roster/cats.json')
    epoch=final['epoch']
    def m(i):
        x=get('endurance_overall',epoch=i)
        assert len(x)==3
        return f(mean(x,'metres'),1)
    w.p('For Live, three trios trained for 400 decisions per race. Eight starts chose round '+format(epoch,',')+
        ' of 2,048 for all. On 20 other starts the five-event mean went from '+m(512)+' m at round 512 to '+
        m(epoch)+' m. Extra practice coincided with a lower learning rate. This exhibition uses 25% gravity and 5% friction. Longer races rescale the clock beyond training.')


def last(w,ready):
    w.h('When a fast runner is upside down')
    w.p('Atlas from seed 40091 spent 10.11 s inverted on average in its 48 Earth-start surprise races. This pair also had the largest switching gain, +5.27 m. We chose that trio after inspection for a separate all-ice demonstration. On a new start Atlas won with 62.37 m, including 61.95 m while inverted, measured at 100 Hz.')
    w.sub('Should the reward pay for those metres?')
    w.p('We trained eight new sets of Atlas policies from scratch. One earned displacement. One also paid 0.005 times the sum of squared motor requests per decision. The third lost forward credit when the torso ended the decision more than 90° from upright. Backward steps always cost distance. We scored 12 new starts with the same fixed and changing weights at 20 Hz.')
    if ready:
        credit_result(w)
    w.sub('A different clock for the classroom')
    if ready:
        live_result(w)

    w.h('What the race establishes')
    w.p('*For a coach,* the two studies give little reason to prefer switching practice. Jolt trailed Atlas on Earth-start surprises in both groups. Switching reduced that deficit relative to fixed tracks in the first study. In the second, the effect reversed and the controller term was close to zero. A slower athlete can still lose less ground to a surprise.')
    w.p('*For choosing an algorithm,* PPO gave the strongest results for six continuous controls at this budget. Changing the target or cutting optimization to one pass reduced distance on each seed. Clipping width alone gave mixed results. The procedure takes more computation per sample.')
    w.sub('Limits and a next experiment')
    w.p('The main races used planar bodies, simulated contacts and accurate physics gauges. We varied starts and timing within a narrow range. A strong gait can depend on one training seed and one body. A next experiment could train with and without gauges, then compare both on unannounced changes.')
    w.sub('How to check the work')
    w.p('From the Research folder, run *python3 verify.py --files* to check the archive and reconstruct the estimates. REPRODUCE.md covers training and replay. We checked raw densities, motor limits, exact exposure, terminal values and returns. Each swap had to match an uninterrupted handoff from reset. A separate asymmetric test caught exchanged off-diagonal records.')
    if ready:
        cost=one('compute',stage='all')
        assert int(cost['segments'])==len(read('ledger'))
        w.p('Across '+cost['segments']+' training segments we logged '+f(float(cost['decisions'])/1e6,1)+' million decisions in '+f(cost['summed_worker_hours'],1)+' combined worker hours. Run *bash tools/reproduce.sh replay* to reproduce one start directly from the model and actor weights. We replayed all 26,624 natural races and 55,296 handoffs this way.')
    w.p('Gymnasium supplies the bodies. MuJoCo simulates them. Stable-Baselines3 and PyTorch implement PPO. Codex assisted with design, programming, analysis, verification and writing. The stadium uses supplied AI-assisted artwork. Every filmed pose comes from the simulation. The figure gallery provides the individual results behind the summaries.')


if __name__=='__main__':
    w=Paper()
    opening(w,True)
    middle(w,True)
    later(w,True)
    last(w,True)
    assert len(w.headings)==20
    w.references(ORDER)
    w.save(ROOT/'generated/proof/Impossible_Olympics.docx')

