# The Impossible Olympics
## AI learns to run under ridiculous conditions

**Implementation design · 14 December 2026 · University of Haifa · presentation 31 December · [Stage 0–2 development results](reports/STATUS.md)**

[Course evidence, boundaries and changes](COURSE_SCOPE_AUDIT.md) · [Scientific protocol](#protocol) · [Execution stages](#stages)

**Design decision.** Train continuous Gaussian PPO from scratch in three ordinary, fully observed tasks. Protect independent Atlas–Jolt training pairs. Use the same held-out races to measure distance, isolate the advantage associated with switches and investigate what the athletes bring into the disturbance. The race result can favour either athlete.

Picture three wind-up racing cats already at full stride. A bell rings. The track turns to ice. One cat keeps sprinting in place while a translucent copy of that very same cat disappears up the track. Freeze the picture. **How many metres did the ice just cost it?**

That ghost is a second simulation from the identical start in which the bell did nothing. The gap on screen is a quantity in the paper. It can even be negative. Keep the footage if the ice helps.

**The question** — If two athletes spend exactly the same amount of practice time on each surface, under each gravity and with each motor setting, does practising the *changes themselves* give one an advantage in a changing world?

This matters for a robot that encounters a slippery patch after building up speed or loses an actuator under load. Starting safely under difficult conditions and entering those conditions mid-stride can put the controller in very different states. The experiment can inform how to allocate a fixed simulation budget. It cannot establish real-world safety or sim-to-real transfer.

### 1 · Three athletes, one body

Use **Gymnasium HalfCheetah-v5 in MuJoCo**, presented side-on as a little mechanical racing animal with a hinged-looking silhouette, bib, single expressive visor and distinctive ear shapes. Draw these details only in replay. Keep the head rigidly attached to the torso. Let the simulated feet, body pitch and collisions do the acting.

| Bib | Name | Practice from the first step | Audience bet |
|---|---|---|---|
| 01 · vermilion · lightning | Blitz | Ordinary Earth only | Will a specialist build an unbeatable lead? |
| 02 · blue · globe | Atlas | All four worlds, one per episode | Is knowing every world enough? |
| 03 · violet · zigzag | Jolt | Same worlds and exact exposure as Atlas, with unpredictable swaps | Is it worth practising the transition? |

Each name represents a training recipe repeated across independent seeds. Every entrant has the same sensors, body, network, objective and training budget. They run in separate copies of the simulator against a common clock. They cannot collide, see each other or learn during the meet. This is single-agent RL with a competition at evaluation.

The [environment specification](https://gymnasium.farama.org/environments/mujoco/half_cheetah/) gives six continuous controls, a compact observation, and no early termination on a tumble. That last property makes both recovery footage and exact exposure matching possible. A [Walker2d](https://gymnasium.farama.org/environments/mujoco/walker2d/) biped has a more human silhouette but by default can end the episode before the surprise. Different morphologies would confound training with anatomy. Pilot continuous running before investing in broadcast graphics.

### 2 · The meet

Each heat lasts **256 decisions, 12.8 simulated seconds**. Furthest net horizontal displacement at the horn wins. Use the root position relative to its own start, including backwards movement. A wipeout costs time and the athlete can still recover. Keep flips legal. If an athlete wins by scooting upside-down, show the judges checking the rules and explain what the reward actually taught it.

| Event | Race script | What to watch |
|---|---|---|
| **The Qualifier** | Ordinary Earth throughout. Counts for points. | Show the favourite at normal speed. Ask for a show of hands before revealing the training camps. |
| **Moon Bounce** | Gravity drops to 0.40 of normal, then returns without warning. | Mark time off the ground. Freeze just before normal gravity returns. Who is about to land badly? |
| **The Butter Track** | Sliding friction drops to 0.25 of baseline, then returns. | Highlight a planted foot sliding relative to fixed track markings. Replay the no-change ghost here. |
| **The Sleepy Leg** | Rear leg motors deliver 35% of the requested command, then wake up. | A battery icon flickers out. Compare rear commands with delivered control and watch the front leg. |
| **The Medley** | Earth → one abnormal world → another → Earth. No Earth interval between the two. | The class picks the order of two worlds. Direct transitions between abnormal worlds were withheld from both camps. |

Names are theatrical. Moon Bounce is reduced gravity, not a lunar simulation. The whole track changes synchronously, so every racer gets the same time under the disturbance. Use a stadium-wide light change, never a painted boundary that slower athletes have yet to cross.

**Scoring.** One show heat per event, 3/2/1 points by distance, averaged points for ties at the displayed centimetre precision. Share gold on equal totals. Every event counts equally. Lock the first final training seed and first show start for each race before seeing test results. Use that same trio throughout. Pre-render both Moon → Butter and Butter → Moon. The audience chooses which counts for the exhibition, and the paper evaluates all six orders. Label the on-stage winner “Tonight’s champion.” Report repeated three-way standings only for complete trios. Never select a close finish after inspecting the test set.

**Visual direction.** A side-on broadcast with three stacked lanes, fixed bibs, a common metre scale and a miniature full-course position strip. Use separate labelled close-ups when the field spreads. No independent tracking cameras masquerading as a tie. Save the ghost for a single enlarged lane. Draw a horizontal bracket between the two torsos and display the signed gap in metres. Use shapes as well as colours. Keep the on-screen graphics silent about future changes. A bell and visual flash signal the actual first affected step. Put three gauges for gravity, grip and rear power on the broadcast. They show the same values available to the actor and critic. The sport should be understandable on a muted classroom projector.

**The second reveal.** Stop one frame before the butter arrives. Ask “Would Atlas still slip if Jolt took the controls right now?” Fork that exact pose and momentum. Put Jolt’s violet visor on one copy. Show both continuations on ice, then their ordinary-track twins. The athlete swap is an offline experiment. It never changes a medal result.

### 3 · What the athlete learns

**Finite race.** Use [HalfCheetah-v5](https://gymnasium.farama.org/environments/mujoco/half_cheetah/) with its standard reset distribution, flat translation-invariant track, no early fall termination, five physics steps of 0.01 s per action. Index actions t = 0,…,255. The state at 256 is terminal. Replace the default limit, return true termination at the horn and set the final value to zero. No reset, terminal flag or cut to return estimation at a switch. Start every rollout at the beginning of a race.

**State for both networks, 21 numbers.** Eight positions excluding root x, nine velocities including forward speed, current gravity, grip and rear-power multipliers, and (256−t)/256. Use Earth-centred gauge values (multiplier minus one), raw position coordinates, linear velocities divided by 10 and angular velocities by 20 as initial fixed units. Record these units and review input ranges in pilots. No running statistics across athletes. Keep x in logs and snapshots. Translating the whole body alters neither the laws of motion, the time-based event rule nor the reward Δx. Test this with a translated trajectory. Do not introduce position-triggered hazards. Verify no extra motor memory, disable solver warm starts consistently for reference and experiment, and keep all other external inputs fixed. The dashboard reveals the present world before every action. Neither network sees a future draw, race script or rival.

**Initialization safeguard.** After orthogonal initialization, zero only the first-layer weight columns 17–19 (zero-based) in both the actor and critic of every camp. Leave them trainable. Blitz sees only zero gauges and retains neutral direct responses. Verify with input perturbations and gradients.

**Continuous Gaussian policy.** Output six means and learn six state-independent log standard deviations, initialized at −0.5. Sample one independent Gaussian per motor given the state. Let z be the sampled vector, u = clip(z,−1,1) the command, and Du the delivered motor input with the current rear-power multiplier on the rear three controls. At evaluation use the clipped mean, recomputed each step. Never update parameters during races. This tests the deterministic version of a stochastic training policy. Report saturation and actual delivery per motor.

Treat z as the policy action and clipping as a fixed control interface. PPO must store z and its original joint log density, summing the six log densities. Evaluate the new density at that same z. Using a Gaussian density at clipped u instead can corrupt the ratio. This is distinct from clipping the PPO objective. Check the pinned implementation against the [SB3 distributions](https://stable-baselines3.readthedocs.io/en/master/common/distributions.html) and [rollout source](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/common/on_policy_algorithm.html). Keep the existing Gym Box interface and audit the stored samples.

**Reward decision.** Start with rₜ = xₜ₊₁ − xₜ and γ = 1. For every episode, Σrₜ = x₂₅₆ − x₀ exactly up to rounding. This directly scores the race, including backward slips. A bounded episode needs no infinite-horizon argument. The equality concerns the sampled trajectory. Approximate value estimates, GAE, clipped updates and use of the mean action at test time can still affect performance.

Use fixed positive scaling k·rₜ only if the pilot shows a numerical benefit. k = 1 is the default. k = 0.1 keeps targets smaller and k = 20 expresses the step signal as velocity. Recompute physical metres independently. Scaling preserves the ordering of returns but can change optimization through value loss, clipping of gradients and optimizer numerics. Never mistake scaling for a different athletic goal. Do not combine γ = 1 with a continuing-task timeout or moving reward normalization.

If a stable displacement policy wins by dragging its head or cannot learn to run, test the conventional alternative rₜ = Δxₜ − 0.005‖uₜ‖² at γ = 1. This is the [standard speed-minus-control reward](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/mujoco/half_cheetah_v5.py) in distance units, with effort charged on requested bounded commands even during weakness. It may reduce flailing and does not guarantee running. If late credit remains unstable, test γ = 0.99 separately on pure displacement. Discounting favours earlier metres and sacrifices exact alignment. Log both physical distance and actual training return for any fallback. Select one objective for all camps before final runs, with the rules in §8. Never add a hidden judging penalty for an amusing gait.

**Course method.** A feed-forward actor and value critic approximate π and V. The [course summary, pp. 9–11](Impossible_Olympics_Fresh_Start/Course/Originals/course_summary.pdf) covers policy gradients, PPO clipping and generalized advantage estimation. Calculate δₜ = rₜ + γV(sₜ₊₁) − V(sₜ), Âₜ = Σₖ(γλ)ᵏδₜ₊ₖ through the horn, and fit the critic to V_old + Â. For ρ = exp(log π_new(z|s) − log π_old(z|s)), maximize the sample mean of min(ρÂ, clip(ρ,1−ε,1+ε)Â). In a classroom example, a density ratio of 1.5 and advantage +1 contribute 1.2 with ε = 0.2. With advantage −1 the contribution is −1.5. Clipping limits one incentive, with no guarantee of safe steps. Explain one real stride by comparing its one-step error with the weighted sum through a poor landing.

**Starting settings.** [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html), PyTorch CPU, separate actor and critic with two hidden layers of 64 tanh units each, Adam at 0.0003 constant, 6 × 256 samples per rollout, minibatch 128, 10 epochs, λ = 0.95, ε = 0.2, value loss coefficient 0.5, gradient norm cap 0.5. No entropy bonus, value clipping, adaptive exploration, KL stop or advantage normalization. Use fixed scales first. Diagnose saturation, action spread, value errors, gradient norms and clip fractions. A discrete Q network would require enumerating joint commands. Gaussian PPO preserves fine control and lets us balance each fresh batch. One learner keeps the training question interpretable.

### 4 · Exact exposure without synchronized switches

For each independent seed initialize Atlas (A) and Jolt (J) with identical random weights and separate optimizers. Match initial poses by lane and episode. Start Blitz from the same initialization for each complete trio. Keep streams separate for initial weights, reset poses, starting worlds, pairings, coins, policy noise, minibatch shuffles and evaluation. Use independently generated seed families. No shared trained checkpoint. Save the untrained, 10%, 25%, 50% and final versions for the montage. Round checkpoint times to complete updates.

| Camp | Six initial lanes, randomly permuted | Between actions |
|---|---|---|
| Blitz | E E E E E E | Always Earth |
| Atlas | E E E M B S | Each lane keeps its initial world |
| Jolt | Same initial assignment as Atlas | Rematch and toss independent coins |

E is Earth. M, B and S denote Moon, Butter and Sleepy. For each of the 255 boundaries, use **current** memberships. Draw a fresh uniform one-to-one matching of the three Earth lanes with the three abnormal lanes. Toss three independent coins with probability p = 2/255. For each success exchange only the two world labels simultaneously. A body stays in its lane with all its momentum. Reapply parameters from immutable baselines and expose the new gauges before the next command. Use a single coordinated vector environment or generate the entire six-lane table in advance using these rules. Only the current column reaches the agent. Test that a vector reset never advances the following episode twice.

For any one Earth lane, the next world stays Earth with probability 1−p and is each of M, B, S with probability p/3. An abnormal lane returns to Earth with probability p and otherwise stays. Fresh matching prevents a lane from being tied to one abnormal world. No direct M ↔ B or other abnormal-to-abnormal transition occurs. Every lane expects two switches, with some uninterrupted episodes. Matching produces dependence within a batch even with independent coins. It removes the old global shock and does not create six independent trained agents.

**Invariant.** Both camps have 3 E, 1 M, 1 B, 1 S at every decision. In a complete update that is 768, 256, 256, 256 transitions, respectively. Check actual applied values before each step. Assert exact counts, matched starts and equal update budgets. Check empirical transition frequencies over many developer batches against the probabilities, allowing sampling variation. Under the proposed final budget each athlete experiences 1,572,864 transitions. Atlas and Jolt each receive 786,432 Earth and 262,144 per abnormal world.

The treatment is the temporal arrangement of physics at fixed marginal exposure. It changes the visited poses, action sequences, within-batch correlations and value targets. Matching the worlds cannot hold all of those fixed. Blitz is a specialist reference and sees new gauge values in competition. His results cannot isolate the switch effect.

<a id="protocol"></a>

### 5 · Three linked analyses

**One evaluation bank.** Freeze 16 held-out starts, separate from development and exhibition starts. Use the same initial physical state and timing across policies and directions for each block. Before training, draw integer a in 48–88 and b in 144–184, four starts per combination of early/late halves (split after 68 and 164). Use the same a and b for all three abnormal worlds X within a start. Intervals are [0,a), [a,b), [b,256). The standard tests deliberately fix two changes for comparability. They do not estimate average return under Jolt’s random training schedule.

| Block | Scripts per start | Why |
|---|---:|---|
| Fixed | EEE and XXX for each of M, B, S (4 total) | Baselines for every changing race |
| Complementary | EXE and XEX for each X (6) | Both directions are central evidence |
| Medley | EXYE for all six ordered X ≠ Y, boundaries 64, 128, 192 | Secondary test of direct transitions absent from training |

Here Y is another abnormal world. Run all 16 scripts on 16 starts for 256 full races per policy. Only the first ten scripts per start are essential to the three questions. A fixed script defines its own evaluation task, with world changes determined by its clock. Only the current world and time are inputs. Use deterministic actions and no rounding for science. Keep the five-event scoreboard separate. For repeated meets combine EEE and the three EXE races with each medley in turn, averaging within trio first. Six medleys reuse other events.

Let Dᵢ(R) be metres in race R for athlete i. Write Δ(R) = D_J(R) − D_A(R), with J for Jolt and A for Atlas. Compute every expression first within one training pair, start and X. Average over starts, then equally across the three X, then across independent pairs. All differences are signed metres per race.

#### RQ1 · Does switch practice improve racing under changing physics?

Primary sporting outcome **P = Δ(EXE)**. Positive means Jolt finishes ahead on average in the three surprise events. Report total distance for both athletes and the paired gap. Also show Δ(XEX) and the average changing-race gap W = [Δ(EXE) + Δ(XEX)]/2. The primary direction starts on Earth because that is the public race. The reverse direction can expose a different result. A positive P alone cannot establish better disturbance handling.

#### RQ2 · Is any gain specific to switches?

Use two complementary races together. At every decision EXE + XEX includes one Earth lane and one X lane, just like EEE + XXX. They also have the same pair of starting and ending worlds. Define

> G = [Δ(EEE) + Δ(XXX)] / 2  
> **T = W − G**  
> T_E = Δ(EXE) − Δ(EEE), and T_X = Δ(XEX) − Δ(XXX).  
> Therefore T = (T_E + T_X)/2 and P = Δ(EEE) + T_E.

**T is the central specificity contrast.** Give it equal space with P, including the two directional terms. Show the changing and fixed differences before subtracting. A positive T means Jolt’s relative performance improves when identical exposure is rearranged. It can occur if Jolt loses badly on fixed tracks yet still loses by less in changing races. A positive P with T near zero is compatible with generally better locomotion. Opposite directional signs warrant separate explanations. This comparison includes the return switch, carryover, posture and timing. It does not measure a pure reflex time.

#### RQ3 · Better control after the bell, or a better position going in?

**Run a crossed replay from the first boundary in both directions.** That second direction lets this analysis add back to the entire RQ2 contrast. Use every scheduled start, with equal weight from each donor. No filtering on speed, foot contact, upright posture or later success.

1. For each trained A–J pair and X, choose starting world U and alternate V. Use (E,X) and (X,E). From the matched reset let each donor d ∈ {A,J} drive in U through action a−1. Save the physical state at a **before** changing the gauges or choosing action a. Include full simulator integration state and clock. Both donor states have the same elapsed time but generally different poses and velocities.
2. From each saved state run both frozen controllers c ∈ {A,J}. Each gets two otherwise identical continuations. In **stay**, U persists. In **change**, V applies from a to b−1, then U returns through the horn. Restore before every branch. Recompute the observation for the branch’s current world. Never carry a donor’s chosen action across the fork. Controllers have no recurrent memory or updating statistics.
3. Measure remaining displacement from the fork, not absolute finish x. Denote it by Y(d,c,change) or Y(d,c,stay). Define **F_dc = Y(d,c,change) − Y(d,c,stay)**. A less negative F means less distance lost to the change. An unexpectedly helpful change gives positive F. The ghost gap displayed as metres lost has the opposite sign.

| Donor state ↓ / controller → | Atlas | Jolt |
|---|---:|---:|
| Atlas | F_AA | F_AJ |
| Jolt | F_JA | F_JJ |

Each cell is a difference of two actual continuations. Preserve all eight raw outcomes. For one direction U, the diagonal comparison equals the naturally occurring disturbance advantage T_U. Prefix distances cancel because the stay and change prefixes for each donor are identical. The off-diagonals let us hold the exact starting body fixed while changing its controller.

> **Controller C_U** = [(F_AJ − F_AA) + (F_JJ − F_JA)] / 2  
> **Starting state S_U** = [(F_JA − F_AA) + (F_JJ − F_AJ)] / 2  
> **Interaction I_U** = (F_JJ − F_JA) − (F_AJ − F_AA)

For example, I_U is also the difference between the state effects under the two controllers. The two possible paths from AA to JJ change controller first or donor first. Average the two paths equally. The off-diagonals cancel, giving **C_U + S_U = F_JJ − F_AA = T_U**. Thus

> **P = Δ(EEE) + C_E + S_E**  
> **T = (C_E + C_X)/2 + (S_E + S_X)/2**  
> **W = G + T**

These are exact sample identities with identical starts, endpoints and weights. They separate general Earth performance from the differential response in the public race. Apply the same equations at a+40, b and b+40 as secondary time cuts. Initial response uses the first two seconds after a. Measure two-second post-restoration recovery by subtracting the value at b from the value at b+40 for each branch and each contrast. At b the return has not affected motion yet. At the horn the contrast includes both transitions. The difference between two time cuts measures additional relative distance over that interval.

**Illustration only.** If (F_AA, F_AJ, F_JA, F_JJ) = (−8, −5, −7, −2) m, the diagonal gain is 6 m. C = 4 m, S = 2 m and I = 2 m. The two controller effects are 3 and 5 m. I is a diagnostic, never a third term to add. Check the identities per block before averaging.

**Interpretation limits.** C measures relative disturbance handling by these two frozen controllers across a balanced mixture of donor states. S measures whether states reached by one athlete reduce the change penalty across those same controllers. It bundles speed, orientation, leg phase and contact. A slow gait can have little speed to lose. Report raw stay and change distances, approach speed, pitch and foot contact alongside F. If the two conditional controller effects disagree or swaps fail even on the unchanged track, emphasize compatibility and show all cells. Crossed states may be unfamiliar. Equal splitting assigns half the interaction to each component by convention. No unique causal percentage, deliberate anticipation, isolated gait mechanism or real-robot guarantee follows. Avoid shares when effects cancel. A smaller loss is not necessarily a faster race.

**Precision and integrity.** With a shared Earth prefix, its three X-specific copies are reused data, never three independent observations. A full pair has 16 × 3 × 2 = 96 directional blocks, 192 donor snapshot references (128 unique snapshots when Earth prefixes are shared) and 768 continuation runs before reuse. Reuse is safe only after exact replay checks. Treat the training pair as the independent unit. Plot P, G, W, T, C and S as paired dots with means, medians, ranges, sign counts and leave-one-pair-out means. Plot each direction and event as well. Predeclare one nominal torso length measured from the model as a practical reference. With few seeds emphasize variation and describe small or inconsistent effects as inconclusive. No number of forks substitutes for another independent training pair. Report all three questions even if Jolt loses.

### 6 · What the closest research does and leaves open

[Mráz and Biedenkapp, Dynamic Context Scheduling, §§3–4.1](https://arxiv.org/html/2608.20799v1) vary context inside PPO training episodes and evaluate final policies deterministically on **static** context grids, including values outside the training range. They study CartPole, BipedalWalker and CarRacing, with and without the context visible. Their §4.4 coverage diagnostics found similar fractions of visited bins across schedules. That does not settle whether the distribution of states immediately before a change matters. The same occupied bins can have different frequencies, velocities and contact phases.

Our fixed races overlap with their evaluation idea. Our main outcomes use known magnitudes in changing races, exactly matched training counts, complementary race pairs and crossed controller continuations. We do not tune a scheduler, reproduce their context grids or infer that one framework is superior. Their §4.3 reports unstable rankings with few search seeds, another reason to spend compute on independent final pairs. [Feng et al., §5](https://proceedings.neurips.cc/paper_files/paper/2022/file/cf4356f994917177213c55ff438ddf71-Paper-Conference.pdf) already examine changes within HalfCheetah runs. Claim no priority for changing physics. Cite [PPO](https://arxiv.org/abs/1707.06347) and [GAE](https://arxiv.org/abs/1506.02438) for the two course methods. Compare questions and controls rather than incompatible raw benchmark scores.

### 7 · Implementation contracts and acceptance tests

Use Python, Gymnasium, native CPU MuJoCo, SB3, NumPy, structured run manifests, tabular episode results and matplotlib. Render only selected trajectories offline from logged world-space geometry, using a simple vector drawing layer and FFmpeg. Capture substeps for slow motion if needed. Render the original trajectories at their actual times. A stock side-view recording plus a scoreboard is the fallback.

1. Give each environment its own model and baseline parameter snapshot. Restore from baseline before applying any world, including on reset. Set vertical gravity directly. For ice, scale the first friction component on the floor **and all colliding body geometries**. The [stock XML](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/mujoco/assets/half_cheetah.xml) and [MuJoCo mixing rules](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters) explain why changing only the floor can silently leave traction unchanged. Check actual contact coefficients. Identify rear controls by name.
2. Separate the schedule generator, dynamics wrapper, training, evaluation, statistics and replay. The replay reads trajectories and results directly. Store version pins, commit, configuration, seed streams, initial weight identifier, input scales, event times, physics values and run status. Record pose, velocity, contacts and requested/delivered actions for replay and diagnostics.
3. Match a reference simulator with the same solver settings on a fixed command tape for 256 decisions, comparing motion separately from the changed reward. Verify gravity by free flight, friction at actual contacts, delivered rear power, gauge timing, restoration, lane isolation and finite values. Verify reward telescoping, terminal targets, Gaussian samples, likelihood ratios and an update against hand calculations. Inspect natural forward footage, inversion time, contact slip and time airborne.
4. Use MuJoCo’s [integration-state interface](https://mujoco.readthedocs.io/en/stable/programming/simulation.html) for snapshots (mjSTATE_INTEGRATION with mj_getState and mj_setState). Save model identity and mutable model parameters separately, plus time index, active world, schedule cursor, wrapper counters and all random-generator states. No policy memory. Rebuild identical isolated models on restore, reapply world parameters from baseline, restore state, set branch physics and refresh derived quantities consistently before reading the next observation. Do not call reset or advance a step at a fork. Pin hardware, builds, CPU inference batch shape and precision for all replay comparisons.
5. Developer checks must replay all four controller combinations for stay and change from reset, with independently selected donor and recipient switching before action a. Reject a deliberate AJ/JA transposition even if the diagonal sum holds. Validate every branch step for step, including the first changed action. Check identical repeated restore, null disturbance (all F zero), identical controllers (C zero), duplicated donor state (S zero), and the §5 identities. Seek bitwise-equal trajectories on the same stack, require maximum absolute state and action error ≤ 10⁻⁸ and distance residual ≤ 10⁻⁶ m. Fix divergent restores before interpreting swaps. If exact restoration fails, rerun each deterministic prefix from reset and verify identical fork states. If that also fails, report RQ3 unavailable while keeping independently validated RQ1–2. Never discard difficult poses.
6. Store one run row per seed, camp, configuration and checkpoint. Key race rows by run, reset, world sequence and boundaries. Key fork rows additionally by direction, donor, controller, branch and snapshot ID. Store start x, x at a, a+40, b, b+40 and horn, raw return, physical metres, failure flags and replay hashes. Join records by IDs, verify one row per expected cell and compute from full precision. Preserve failed learners, rerun documented infrastructure errors on the same seeds, flag incomplete pairs and never replace a disappointing seed. Provide dependency lock, clean-run guide, smoke test, saved-weight evaluation, figure regeneration, replay instructions and upstream license notices for [Gymnasium](https://github.com/Farama-Foundation/Gymnasium/blob/main/LICENSE), [SB3](https://github.com/DLR-RM/stable-baselines3) and [MuJoCo](https://github.com/google-deepmind/mujoco).

<a id="stages"></a>

### 8 · Execution stages

Dates are planning targets in Israel. Student A owns learning, diagnostics and paired analysis. Student B owns physics, the fork harness and replay. Both review the other’s checks, write the report and present.

| Stage | Dates | Work and decision gate |
|---|---|---|
| 0 · Contract | Dec 14–15 | Agree on state, reward, transition order, seed allocation, three contrasts and dashboard. Resolve the written deadline separately. |
| 1 · Can it run? | Dec 16–17 | Establish reference parity, terminal handling and throughput. Train Earth pilots and inspect real strides. Delay styling until forward locomotion works. |
| 2 · Can it race? | Dec 17–19 | Resolve scales and objective, calibrate the three worlds, run short paired pilots, verify exposure and crossed restores. Freeze objective and event strengths. |
| 3 · Select settings | Dec 19–20 | Screen a small common PPO grid. Freeze choices, test manifest, analysis weights, sample count and exhibition seed before final training. |
| 4 · Protect replication | Dec 21–25 | Train one show trio, then complete independent Atlas–Jolt pairs in fixed order. Audit manifests and numerical health. Finish optional Blitz runs only after pair capacity is secured. |
| 5 · Answer all three | Dec 26–27 | Evaluate locked scripts and forks. Verify the identities. Generate the three aligned figures, event clips and both voted endings. |
| 6 · Deliver | Dec 28–31 | Trace a plotted point to its logs, reproduce one replay, rehearse twice with offline backup, have a report draft by Dec 30 and present Dec 31. |

**Stage 1–2 pilot protocol.** Start with two development seeds at 512 updates each on ordinary Earth, evaluating at 128, 256 and 512. At 512 aim for at least 8 of 10 fixed development starts per seed above ten model torso lengths, visible recurring foot propulsion and less than 20% of frames inverted in the median run. This is a project feasibility threshold, never a final seed exclusion. Check both camera and logs. If a learner stalls, check motor signs, finite values, reward arithmetic, observation magnitudes and clipped action fractions first. If signal or target scale is poor try one fixed scale in the direction suggested by diagnostics, holding everything else fixed. Compare on the same development seeds. If needed use the §3 reward alternatives one at a time. Reserve up to six Earth runs of 512 updates in total plus one 512-update A–J pilot pair. If more are required, spend grid budget first. Choose pure undiscounted displacement whenever feasible. Among passing scales prefer k = 1, otherwise the one with higher median validation distance. Document every trial. Do not optimize for a Jolt win.

For gravity, friction and rear power start at (0.40, 0.25, 0.35) of Earth. For each separately, allow one milder value (0.65, 0.50, 0.60) or stronger value (0.25, 0.12, 0.15). Verify physical changes and compare paired pilot clips and signals. Weaken only for near-total immobilization (less than one torso length of progress during the changed interval on at least 9 of 10 starts). Strengthen only for an imperceptible behavioural effect (median absolute gap at b below half a torso length and no visible gait difference). Log the physical diagnostic and selection before comparing camps. Retain inconvenient results. If the paired pilot cannot move, diagnose or extend training equally before scaling up.

**Stage 3 shared search.** Learning rates {0.0001, 0.0003} × clip widths {0.1, 0.2}, two new development seeds and both A and J for 256 updates each. Continue the best two settings in their own environments for 256 more updates each. Rank by equal-weight camp mean, weighting the four fixed and six changing validation scripts as two equally weighted groups, using eight validation starts per script. Break ties by lower seed spread then lower rate. Use final validation distance, never T or the Jolt–Atlas difference. Show learning curves and numerical diagnostics even for failed trials. Keep final seeds and all test and show starts disjoint from development. If shortening, retain the screen or baseline settings and report the limitation.

**Stage 4 budget.** One update is 1,536 transitions. A production run is 1,024 updates. Aim for eight independent A–J pairs and one equal-budget Blitz for the exhibition. Additional Blitz seeds support secondary standings. All figures are unbenchmarked planning estimates.

| Allocation | Transitions |
|---|---:|
| Pilot allowance, 4,096 updates | 6,291,456 |
| Shared search, 6,144 updates | 9,437,184 |
| Eight A–J pairs | 25,165,824 |
| One Blitz | 1,572,864 |
| Planned total | 42,467,328 |
| Optional total with eight Blitz runs | 53,477,376 |

At sustained aggregate 500, 1,000 or 2,000 training transitions/s the planned total takes about 23.6, 11.8 or 5.9 hours before evaluation. Time real rollouts with updates and checkpointing, measure fork throughput separately and reserve 50% slack. Compare in-process vs subprocess coordination and independent CPU jobs. No cluster assumption. If throughput is poor, cut extra Blitz runs, elaborate rendering, broad tuning, medley repetitions and secondary time cuts first. Keep the five show events, one Blitz, complementary races and both directions of the swap. If necessary use eight common starts for **all** core analyses, preserving equal donor weights. Reduce independent pairs last, aiming for at least five. Choose budgets before final results and report smaller samples as exploratory. Stop expansion for a broken simulator or failed locomotion gate.

### 9 · Presentation and report

| Clock | Broadcast |
|---|---|
| 0:00–1:00 | First attempts, first stride, then a competent cat. If one moves backwards, award a provisional medal for the wrong direction. |
| 1:00–2:30 | Show the qualifier and let the class pick a favourite. Reveal the training camps. |
| 2:30–4:30 | Explain the gauges, Gaussian controls, reward and one PPO update. Show six coloured lanes trading worlds while counts stay fixed. |
| 4:30–7:00 | Moon, Butter and Sleepy. Freeze the Butter Track, display the ghost gap and ask whether the problem was the driver or the landing pose. |
| 7:00–8:30 | Class votes on the medley. Play the local clip and award the cup. |
| 8:30–11:00 | RQ1 paired finishes and RQ2 complementary races. Did the class just see a representative result? |
| 11:00–13:30 | Swap the visors at the bell. Show both donor rows, both controllers and the unchanged twins. Explain any disagreement honestly. |
| 13:30–15:00 | Answer in metres, state the chief limitation and leave a buffer for questions. |

Pre-render a continuous offline backup, two endings and score stills. No network or live training in class. For the [official report](Impossible_Olympics_Fresh_Start/Course/Originals/final_project.pdf) aim for 12–14 pages excluding references, Arial 12, 1.5 spacing and one-inch margins. Allocate 2 pages to motivation and prior work, 2 to the MDP, 2 to PPO and pilots, 2 to protocol and replay checks, 3–4 to paired results and 1–2 to interpretation, limitations and contributions. Include seed traces, tuning table, exposure counts, raw crossed outcomes and reproducibility instructions. The [course package](Impossible_Olympics_Fresh_Start/Course/Requirements.md) leaves the submission date and channel unconfirmed.

**Closing line, filled only after analysis.** “In the surprise races Jolt finished ___ metres ahead of or behind Atlas. Across both starting worlds, changing the physics altered their relative gap by ___ metres. When we swapped controllers at exactly the same instant, ___.”
