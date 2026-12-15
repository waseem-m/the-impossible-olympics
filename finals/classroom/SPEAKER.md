# The Impossible Olympics

## Presenter guide

Allow 14 min 20 s for the show and 40 s for questions. Start the timer on the first film. Film time is included. Advance manually. The audience chooses the order of two changes in the Medley. Both endings use the same trained trio and start.

Open index.html. Press F for fullscreen, then Enter to start. Right advances and Left returns. Space pauses a film. Each clip holds on its last frame. M mutes. N shows the notes on the projector. C opens chapters. Press H for help.

Run from the extracted folder, keeping classroom, stadium and generated together. From START_HERE.html, test picture and sound. Use printed notes to keep the ending a surprise.

For a shorter talk, skip the bonus heat and go straight to the practice tape. If video playback fails, open stadium/video/cup-moon.mp4 or cup-ice.mp4 in a video player. Either cut lasts 2 min 7.8 s and contains all five scored heats.

| Time | Chapter | Cue |
|---|---|---|
| 0:00–0:42 | 01 · From the first stumble to a sprint | Play 39.3 s. Speak over the clip. |
| 0:42–1:01 | 02 · Pick a champion | 1 Blitz, 2 Atlas, 3 Jolt. Take a show of hands. |
| 1:01–1:23 | 03 · 01  The Qualifier | Play 20.3 s. Speak over the clip. |
| 1:23–2:05 | 04 · States, actions and rewards |  |
| 2:05–2:35 | 05 · Bonus   /   Does this count? | Play 27.8 s. Speak over the clip. |
| 2:35–3:15 | 06 · Match the training exposure | Press Next change. Lanes 1 and 6 switch worlds. |
| 3:15–4:17 | 07 · Why PPO? One real update |  |
| 4:17–4:50 | 08 · Which algorithm will win? | Poll 1 to 4. Press the number before advancing. |
| 4:50–5:12 | 09 · The algorithm race | Play 21.1 s. Speak over the clip. |
| 5:12–6:07 | 10 · What repeated across five seeds? |  |
| 6:07–6:45 | 11 · How much exploration helps? |  |
| 6:45–7:19 | 12 · 02  Moon Bounce | Play 32.5 s. Speak over the clip. |
| 7:19–7:47 | 13 · 03  Butter Track | Play 26.0 s. Speak over the clip. |
| 7:47–8:15 | 14 · 04  Sleepy Leg | Play 26.0 s. Speak over the clip. |
| 8:15–8:35 | 15 · Choose the Medley order | Press 1 for Moon first or 2 for ice first, then Right. |
| 8:35–9:00 | 16 · 05  The Medley | Play 23.0 s. Speak over the clip. |
| 9:00–9:45 | 17 · What repeated across eight trios? |  |
| 9:45–10:37 | 18 · Reverse the surprise |  |
| 10:37–11:22 | 19 · Change the controller at the bell | Play 43.4 s. Speak over the clip. |
| 11:22–12:16 | 20 · What did the handoffs reveal? |  |
| 12:16–13:03 | 21 · Does temporary power loss tell the whole story? |  |
| 13:03–13:35 | 22 · Can the walker keep taking turns? | Play 31.0 s. Speak over the clip. |
| 13:35–14:20 | 23 · What did the athletes learn? | Pause here for questions. C opens the evidence. |

## Speaker notes

### 0:00–0:42 · From the first stumble to a sprint

How would you teach a mechanical cat to run if you could never show it a single stride? We gave this one six motors and a reward for moving forward. First, it discovers why stadiums employ a medical team. Then you see later versions of the same learner on the same starting pose. Watch the orange runner at the end. Now imagine that halfway down the track someone turns down gravity. Would practising surprises make it better at handling one?

*The first three shots each show six seconds. The fourth reaches the horn. They use Blitz, seed 40011, and the first show start.*

Film [growth](../stadium/video/growth.mp4)

### 0:42–1:01 · Pick a champion

Vote for your champion. Blitz knows Earth. Atlas practises in four worlds, one at a time. Jolt can switch worlds mid-race. All three learn with PPO. Which practice schedule will you back?

*Press 1, 2 or 3. Use Right for the Qualifier.*

### 1:01–1:23 · 01  The Qualifier

The bodies start together but run in independent simulations. No drafting and no collisions. The clock stops after 12.8 seconds. We rank displacement at that instant. Three points for first, two for second and one for third.

Film [qualifier](../stadium/video/qualifier.mp4)

### 1:23–2:05 · States, actions and rewards

Twenty times a second the actor sees pose, velocities, physics and time left. The floor is uniform, so we can omit horizontal position. The actor learns six means and six noise scales. Here the rear foot draws 1.44. The motor gets one. The probability calculation keeps 1.44. This action earns 2.64 centimetres. With discount one the rewards sum to the exact score. What do you think this rule allows?

*Pilot tick 22. The body has two three-joint legs in the plane. A bounded mean action drives each filmed race.*

### 2:05–2:35 · Bonus   /   Does this count?

This is a separate demonstration. We chose the training seed after finding a very unusual Atlas. Watch the middle lane. Would you give it a medal? In the replay, watch what happens to the score as the body turns over. Almost 62 metres upside down, and every one of them counted.

*Seed 40091, new demonstration start 88401. No change to the championship. The optional reward chapter tests three objectives on new seeds.*

Film [loophole](../stadium/video/loophole.mp4)

### 2:35–3:15 · Match the training exposure

Atlas and Jolt start each round on the same six poses and worlds. Advance to the first switch. Lanes one and six trade places. Each decision still has three Earth lanes and one of each other world. We randomly pair the Earth and unusual lanes again at each tick. Three independent coins decide which pairs swap. A lane expects two changes per race, sometimes none. So both camps get exactly the same exposure. The order changes, and their trajectories can diverge.

*Use Next change. The first swap occurs before action 38, at 1.90 seconds. This is the first pilot tape.*

### 3:15–4:17 · Why PPO? One real update

Why PPO? We want continuous actions and we would like to learn more than once from each expensive batch. First we need to decide if an action helped. At this step both pilots have the same reward and value predictions. Reward plus next value minus current value gives a positive TD error. Generalized advantage estimation also credits later errors. A future physics change flips the estimated sign for this earlier action. That is hindsight during learning. The runner never saw the future. PPO compares the density of this six-command draw under two versions of Jolt. The ratio reached 1.377 after one training round. For this positive advantage the clipped objective would stop paying more at 1.20. Other samples can still move the policy farther. Does that recipe actually work?

*Haifa summary, pp. 9–11. This pilot uses width 0.2. For questions press C, then choose Try the PPO clipping rule. Drag the ratio past 0.8 and 1.2.*

### 4:17–4:50 · Which algorithm will win?

Five discrete choices on each motor would already make 15,625 joint settings. We keep the same Gaussian actor. REINFORCE credits all remaining rewards. A baseline subtracts the value prediction. One-step actor–critic uses a TD error. PPO uses weighted errors and a clipped objective. We tried four settings per learner on two tuning seeds. Which one would you pick?

*Press 1 to 4. ACML policy-gradient lecture, pp. 29–31 and 35–36. All four use Jolt’s practice schedule.*

### 4:50–5:12 · The algorithm race

This is the first comparison start. Watch what happens before the track even turns to ice. They have identical bodies and equal experience. We will check whether the order survives a change of seed.

*Training seed 60017 and development start 444000. Each policy stopped at 512 rounds.*

Film [methods](../stadium/video/methods.mp4)

### 5:12–6:07 · What repeated across five seeds?

On five new seeds PPO averaged 40.68 metres and won every comparison. Each score weights fixed and changing races equally. REINFORCE managed 9.06 metres and its baseline version 7.88. Yet the trained baseline reduced gradient variance by 76 percent on identical frozen-policy samples. Less noise alone did not win the race. PPO also took 120 optimizer steps per round. We retuned actor–critic with 128 fresh updates. It averaged slightly below zero. Changing the update frequency changed data collection too. Our evidence favours the whole PPO recipe.

*Five paired seeds and ten starts. The optional chapters show the individual results.*

### 6:07–6:45 · How much exploration helps?

Were we exploring enough? We changed the starting spread and held initial means, worlds and poses fixed. Large draws can hit the same motor limit. The spreads keep learning. Of the three starting spreads, 0.607 gave the highest average with mean actions. In the last two columns we tried sampling after training and using the bounded mean. Exploiting what PPO learned beat continuing to explore.

*Five common seeds per spread. We sampled one action sequence per course and start.*

### 6:45–7:19 · 02  Moon Bounce

Welcome to Moon Bounce. The stadium’s gravity budget just fell by 60 percent. Watch where the next foot lands. The closest pair finishes only about eight centimetres apart. The photo replay uses body position at the horn. Ears are exempt.

*The official race has 40% gravity. Lower gravity need not increase every runner’s highest jump.*

Film [moon](../stadium/video/moon.mp4)

### 7:19–7:47 · 03  Butter Track

Here comes the ice. Watch the streaks at foot contact. Atlas’s typical contact slip rises from 0.93 to 1.70 metres per second, while its speed changes by less than five hundredths. Sliding more does not necessarily mean travelling less.

*Only this filmed intervention. The unchanged control starts in exactly the same physical state.*

Film [butter](../stadium/video/butter.mp4)

### 7:47–8:15 · 04  Sleepy Leg

The rear motors now deliver 35 percent of the requested drive. Atlas slows from 5.20 to 3.46 metres per second during this interval compared with its dry twin. Keep an eye on what happens when power comes back. That turns out to be an important distinction.

*The three front motors keep their full range. There is no added brake.*

Film [sleepy](../stadium/video/sleepy.mp4)

### 8:15–8:35 · Choose the Medley order

You choose the order. Moon first or ice first? This will be the first direct transition between two unusual worlds. The starting pose, clock and competitors stay fixed.

*Select 1 or 2, then Right. The four completed heats count for either order.*

### 8:35–9:00 · 05  The Medley

Remember your vote. The heat goes to whoever travels farthest. The championship goes to whoever earns the most points across all five heats. A specialist can win the sprint and still lose the Cup.

*Both audience options use the prespecified fifth start. All six possible ordered pairs enter the separate research analysis.*

Film [medley](../stadium/video/medley.mp4) or [reverse](../stadium/video/reverse.mp4)

### 9:00–9:45 · What repeated across eight trios?

So much for one night at the stadium. Each row here is a new pair trained from scratch. Each averages sixteen fresh starting states under three surprises. Jolt led in just three of eight pairs and finished 2.24 metres behind on average. The gaps run from an 18 metre loss to a 21.5 metre win. Replaying a runner does not give us an extra independent training seed. The short answer to our first question is that we have no consistent win. But what if one runner is simply faster in all worlds?

*P is the Earth-start gap. Positive favors Jolt. Removing a single pair moves the mean anywhere from −5.64 m to +0.01 m.*

### 9:45–10:37 · Reverse the surprise

Now run the surprise backwards. Every second of ice in the first race has an Earth second in its twin. Together the two races have exactly the same exposure as fixed Earth plus fixed ice. We do this for every event. Jolt trails by 1.87 metres in the changing races and by 2.83 in the fixed races. Subtract the two. Switching narrows the deficit by 0.96 metres on average. Only four of eight pairs are positive. A runner can respond better and still lose. Is that response in the control policy or in the physical state it brings into the surprise?

*The fixed and changing gaps balance both starting worlds. This contrast changes the ordering of physics. It cannot isolate a single neural mechanism.*

### 10:37–11:22 · Change the controller at the bell

Freeze Atlas just before the switch. The top two copies stay dry. The bottom two hit ice. Each pair gets one Atlas and one Jolt controller. They share position, momentum and the rest of the simulator state at the handoff. Now repeat the whole exercise from Jolt’s state. For each controller we subtract its own dry outcome. Every branch was checked against an uninterrupted handoff from reset.

*The four lanes are experimental copies, outside the medal competition.*

Film [swap](../stadium/video/swap.mp4)

### 11:22–12:16 · What did the handoffs reveal?

Read across a row to change the controller while holding the incoming state fixed. Average the two row differences. That gives plus 1.26 metres. Read down each column for the starting-state term, minus 0.30. The terms add back to 0.96 before rounding. The interaction is split equally by convention. Here is the catch. With no change the Jolt controller trails by 4.24 metres from those states. With the disturbance it still trails by 2.98. The positive contribution is a reduction in the deficit. A controller may behave poorly in its partner’s unfamiliar pose. This split alone cannot tell us what the network learned.

*The matrix averages both starting worlds and all three events. The film showed ice from Earth.*

### 12:16–13:03 · Does temporary power loss tell the whole story?

Rear drive was the one event with a positive switching effect in every original pair. We noticed that after looking, so we committed to a new test. We trained sixteen new pairs at the same settings, using thirty-two fresh starts. We required twelve positive pairs and a mean of at least one metre. In the new group the mean was −0.29 metres, with 6 positive pairs. That fell short of the rule. Temporary loss gave −3.91 metres and temporary relief gave 3.33 metres. Why show both directions? Practising a return of power is a different challenge from coping with its sudden loss.

*The new sample stands alone. The one-metre threshold is the torso length used as a practical reference.*

### 13:03–13:35 · Can the walker keep taking turns?

One last problem. A walker can collect an upright bonus and turn into a pogo stick. Watch the two colours. We counted a change only when the other foot led by ten centimetres and carried the load. Its entire job now lasts twenty seconds. We track survival, travel, supported lead changes and whether they continue in the final five seconds.

*A loaded leader carries at least 10% of body weight while the other foot carries less. The slow replay uses actual substeps at one fifth speed.*

Film [stride](../stadium/video/stride.mp4)

### 13:35–14:20 · What did the athletes learn?

The selected walker finished 95 of 100 fresh races. It met all four requirements in 95. That includes fifty metres and twenty supported lead changes, with four in the final five seconds. None of eight fresh training runs repeated it. Switching practice gave no dependable overall win. Our choice of score matters. A runner can win upside down. A controller can lose less distance to a surprise and still lose the race. Would you change your vote?

*Leave 40 seconds for questions. Press C for the new training runs, earlier leg controllers, PPO settings, transfer and recovery.*

## Questions from the audience

**Was the learning budget fair?** We matched the transition budget and the first rollout. PPO had more optimizer work. The extra tests varied the number of passes and tried a faster update cycle for one-step actor–critic. This comparison supports the recipe at this budget.

**Why can PPO use a command the motor cannot deliver?** PPO samples a six-dimensional Gaussian. It evaluates the density of that draw. The environment maps every request to a legal command. The second clip changes the incentive. Press C and open Try the PPO clipping rule.

**Why two racing clocks?** The matched-exposure study uses 12.8 seconds. Separate Live policies train with a 20-second clock. The 40–100 second options are longer simulations with a rescaled clock. They extrapolate beyond training.

**Is a positive switching term enough to win?** No. A general deficit can shrink while remaining negative. Compare actual finish distances before interpreting changes in the gap.

**Why include the race in reverse?** Each pair of changing tracks supplies exactly one Earth and one altered setting at every time. That matches fixed Earth plus fixed altered. A temporary restoration can be easier than a temporary loss.

**Did equal practice mean identical trajectories?** Only the physical setting counts match. Different actions and physics change later poses, rewards and observations. The handoff comparisons hold the complete incoming simulator state fixed.

**What is independent?** Training pairs are the units. Each shares reset conditions and sampling streams within the pair. Extra races and branches increase coverage without creating new trained policies.

**What would count as recovery?** Use the difference from the instant of restoration to two seconds later. A cumulative lead already includes everything that happened earlier. Open The first two seconds back.

**What can the biped result establish?** One walker met the gait goal on 493 of 500 further starts. None of eight new training runs reached 95 per 100. Alternating supported leads are a proxy for gait quality.

## Optional chapters

**Atlas races its unchanged twin** — The translucent twin stays on Earth. Both copies use Atlas. Compare what their lead does for two seconds after the ice disappears. [Atlas races its unchanged twin](../stadium/video/ghost.mp4)

**Compare the physics side by side** — The close views show torso height, contact slip and recent speed. Summary cards cover the full intervention. The published pilot heats and this new filmed trio use different weights. [Compare the physics side by side](../stadium/video/physics.mp4)

**Moon first, then ice** — Start on Earth, visit the Moon, hit ice and come home. The starting pose matches the ice-first version. [Moon first, then ice](../stadium/video/medley.mp4)

**Ice first, then Moon** — Start on Earth, hit ice before the Moon, then restore Earth. The starting pose matches the Moon-first version. [Ice first, then Moon](../stadium/video/reverse.mp4)

**Walking and hopping** — The shared actor sees each leg separately. In the partner test the right leg stays frozen. The left trains with a full-body view. All scores include falls.

**The first two seconds back** — Subtract the value at restoration from the value after two further seconds. Cumulative distance alone still includes everything that happened earlier.

**A steadier gradient** — At each fixed policy we form two gradients on identical samples and compare sums of component variances before clipping. The mean ratio across seeds falls from 1.04 to 0.24.

**Which PPO settings mattered?** — One pass reduces optimizer steps. Changing GAE also changes value targets. A wider clip tests the setting selected by the other, two-camp search. These settings were fixed beforehand.

**What if the gauges go dark?** — Hide the three gauge inputs from already trained policies. The first action changes instantly for both Atlas and Jolt. This measures sensitivity to the channel and does not predict how a policy trained without gauges would perform.

**Transfer to a standard track** — The score here uses speed and effort. The 50-second clock, reward, training budget and evaluation differ from those in the paper. Avoid ranking these results as a leaderboard.

**Try the PPO clipping rule** — Begin with the measured Jolt ratio. The blue curve asks what that same hypothetical ratio would mean with the Atlas advantage. Drag below 0.8, then above 1.2. For negative advantages, lowering the ratio eventually stops helping. For positive advantages, raising the ratio eventually stops helping. Neither gate prevents movement in the harmful direction. Each dot is the contribution of one sampled action before averaging.

**Atlas races three rewards** — All three lanes are Atlas. We changed the training reward and repeated the same ice start. The middle lane reproduces the original upside-down sprint. Watch the two counters. Under the upright rule only 0.38 metres count. This is one case we chose after seeing the failure. Compare the eight new triplets in the posture chapter. [Atlas races three rewards](../stadium/video/rewards.mp4)

**A different reward for posture** — Inverted means the cosine of torso pitch is negative. The new rule cancels only positive travel on those decisions. We preserve all negative increments. A mechanical test of orientation still permits unusual styles.

**Two searches for a step size** — Two rates and two clip widths. Only the best two choices continue from 256 rounds. The separate search fixes the practice schedule to Jolt.

**What if the learning rate was too low?** — Both Monte Carlo variants reached the boundary of the first grid. Keeping the original validation data, we gave them three larger rates and compared on five new seeds. These results stand separately.

**What if the feet have equal grip?** — The old and current model files differ in one foot. We paired all four combinations of grip on thirty fresh starts and changed nothing else. We cannot infer how training on equal grip would turn out.

**How long must one foot carry the load?** — A single supporting contact could last only one decision. A stricter version requires the leading foot to carry the load consistently for four or eight samples. These tests use separate starts after selection. The rows with larger initial noise are stress tests.

**Can we train another good walker?** — The earlier training repeats used a late taper. These eight forks repeat the selected policy’s actual schedule. Each continuation resets the optimizer. They differ only in rate. The last column counts independent seeds meeting the full goal on at least 95 out of 100 starts.

**Were the new starts harder?** — Changing the training group and the start set together leaves an ambiguity. Reuse each group on the other starts. Read down each column for the policy difference, or across each row for the effect of the start set. Averaging each pair of differences splits their interaction equally. The result is descriptive.

**Runners trained for 20 seconds** — The 20-second Live runners had their own training with 400 decisions in each race. Their first 512 rounds reproduced the archived seed exactly. The 40, 60, 80 and 100 second options extrapolate beyond training.

**Will the walker last 100 seconds?** — The Live athlete learned with a true twenty-second race. We changed the clock input to offer longer demonstrations. At each duration we counted survival through twenty seconds and through the entire run. Each fall ends its lane.

**Evidence and credits** — The full report gives source links, assistance credits and limitations. The gallery contains vector figures with their underlying CSV files.
