# How can an athlete become its own teacher?

**Embodied reinforcement learning · evidence review and design rationale · 22 December 2026**

An athlete can teach itself in at least three ways. It **used to** know a skill. It has **occasionally** succeeded. Or it can see **what would have happened** in a simulator. Each produces a different learning signal and requires a different control. The strongest starting point for acquiring a genuinely new skill is the last one, provided the simulator can produce an informative alternative. This is our working hypothesis.

[65 primary sources with titles and first authors](references.csv) · [Experiments and decision rules](ROADMAP.md) · [Academy](../academy/README.md) · [methodological boundary](../../METHODOLOGY.md)

## What would count as learning?

| Objective | Success condition | Control that could explain it away |
|---|---|---|
| **Retention** | The student mastered a skill earlier and loses less of it during later practice. Also report unconditional graduation performance. | Repeat old practice, constrain changes on old states with a recent teacher, and check that the student still moves on request. |
| **Acquisition** | A previously inadequate policy learns to complete legal races on new starts, without assistance during play. | Continue PPO for the same simulation budget. Check the best stored actor. Show a trained expert separately if one supplied information. |
| **Improvement** | Win more paired races than the previous competent actor or reduce a rival's expected conceded distance, with reliability and cost reported. | Simply roll back, continue learning, fit an unfiltered archive, deploy the cheap ensemble, or optimize directly on the same alternatives. |
| **Consolidation** | One deployable policy answers different commands and retains competence across skills, including difficult combinations. | Choose between whole frozen networks using exactly the same observable command. Count extra parameters and state who supplied each skill. |

A policy that stands after training may simply have stopped trying to run. A faster mean among legal finishers can result from losing slow finishes. A model that imitates a brilliant teammate has demonstrated **transfer**. It has demonstrated self-teaching only when the source information comes from the same career or from privileged feedback on its own decisions.

### Evidence standard

This is a targeted narrative review through 22 December 2026. We searched across policy distillation, continual RL, imitation, adaptation, policy improvement, simulation backtracking, games, locomotion, humanoid parkour, manipulation and feedback-conditioned learning. The bibliography follows the order of first appearance. Years refer to the linked record. We checked titles, first authors, identifiers and claims against the linked primary sources. Some very recent results are supported by authors' abstracts. Links to arXiv are treated as preprint evidence here even when another version exists. Full objectives are specified only where the relevant formulation was checked. We did not independently reproduce outside benchmarks or conduct a systematic meta-analysis.

The strongest analogy for our work is a stochastic policy in continuous control acting under its own distribution of states. Research on language and discrete games can suggest an experiment but carries less weight for joints and contacts. Different robots, sensors, demonstrations and success criteria make a cross-paper leaderboard misleading. Recent papers below are **research directions**, with no claim of an absolute state of the art.

**Course connection.** Start with the finite-horizon decision process, partial observations, Gaussian or categorical policies, reward, exploration, value baselines, advantages and clipped [PPO](https://arxiv.org/abs/1707.06347). Follow [the three-site policy](../../METHODOLOGY.md) for course and course-linked material. The additional supervised losses, teacher construction, replay, modular routing and search are attributed external extensions or explicitly identified project designs. SB3 implements part of the learner. MuJoCo, exact resets, the native collision examiner, hardware, numerical checks and film production are infrastructure. A new optimization objective remains a methodological change even when it needs only a few lines of code.

## 1 · Why teaching sometimes fails

[Rusu et al., Policy Distillation](https://arxiv.org/abs/1511.06295) transferred game policies into students and investigated combining multiple teachers. [Czarnecki et al., Distilling Policy Distillation, AISTATS 2019](https://proceedings.mlr.press/v89/czarnecki19a.html) show why a loss alone does not define the procedure. The policy that supplies states, the target distribution and the direction of divergence all matter. For our biped, a small error near takeoff changes the next foothold. A model can have excellent training error on the expert's path and have no useful action on the student's landing.

[DAgger, Ross et al., 2011](https://proceedings.mlr.press/v15/ross11a.html) addresses this problem by collecting expert supervision on states induced by the evolving learner. [On-Policy Robot Imitation Learning from a Converging Supervisor](https://proceedings.mlr.press/v100/balakrishna20a.html) considers a changing supervisor. The distinction matters when updating the teacher itself. [Kim et al., 2025](https://arxiv.org/abs/2505.09546) study the harder problem of a teacher whose privileged observations permit decisions that the student cannot realize.

Three implementation consequences follow.

* **Query on the actual path.** Log the executed command separately from the teacher label. During label collection, a mixed controller changes the behaviour distribution. Train a separate supervised objective on those records. Keep the PPO ratio for fresh, correctly logged on-policy samples.
* **Match what is measured.** For raw independent Gaussians, a fixed covariance shared by both policies turns forward KL into a variance-weighted squared difference of means. With learned variances or clipped commands these objectives differ. Two large positive raw commands can deliver the same saturated torque. Keep raw Gaussian likelihoods in PPO and distinguish them from executed-action regression.
* **Test ambiguity before enlarging the net.** If two almost identical observations require opposite actions, a mean regression can teach a poor compromise. Inspect local label disagreement, distinguish a missing observable from a missing example and try separating commands using existing bits. Do not leak a reset ID, a future fall or the eventual winner into deployment.

## 2 · Retention and the choice of teacher

### A snapshot, a moving target or many memories

[Policy Consolidation, Kaplanis et al., 2019](https://proceedings.mlr.press/v97/kaplanis19a.html) preserves behaviours on multiple timescales. [CLEAR, Rolnick et al., NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html) combines fresh learning with replay, an off-policy component and behavioural cloning. [DisCoRL](https://arxiv.org/abs/1907.05855) couples representation learning and distillation across robotic tasks. They motivate retaining old behaviour while allowing new learning. Our [Memory Coach](https://github.com/waseem-m/the-impossible-olympics/blob/memory-coach/extras/memory/PROTOCOL.md) is deliberately smaller. The teacher is the same body's mean policy at the end of balance. Only 8,192 old observations are stored, no old sample enters the PPO ratio, and the critic still sees current experience. Its natural comparator uses **the same old states** but refreshes the teacher before each PPO update. That is a recent snapshot, distinct from a moving average.

The [CIDER preprint](https://arxiv.org/abs/2608.21899) is a particularly close comparison. It describes frozen historical policies, interactive distillation and retention during a sequence of real manipulation tasks. [Continual Policy Distillation for Soft Robotic In-Hand Manipulation](https://arxiv.org/abs/2404.04219) studies object-specific controllers. [Continual Policy Consolidation](https://arxiv.org/abs/2601.22475) combines prioritized experience, distillation and expandable experts. Success with multiple tasks and a changing data stream gives a reason to test broader teacher coverage. It leaves open whether more historical labels will save a specific gait during new practice.

**Forgetting-aware variant, our proposal.** Reserve a fixed number of calibration starts per earlier skill **from practice only**. Permit a teacher only after its skill has been demonstrated. Estimate decline from repeated paired probes, use a small floor for each acquired skill and distribute a fixed label budget toward the largest declines. Compare with equal replay, fixed recent anchoring and matching refresher episodes. Count probes, storage and extra supervision even when the base policy receives no new action gradient from them. A weak skill can otherwise absorb the whole budget. [RECALL](https://arxiv.org/abs/2606.23617) offers a related example of acquiring targeted recovery data in robot imitation. [Prioritized Level Replay](https://arxiv.org/abs/2010.03934) motivates revisiting situations with learning potential. Our decline rule is our own hypothesis.

### Best-checkpoint self-teaching

A final policy can be worse than one that trained less. [Best Policy Tracking in Reinforcement Learning](https://arxiv.org/abs/2610.34501) studies selection in continuous control. [Reincarnating RL](https://arxiv.org/abs/2206.01626) makes prior computational work an explicit resource. [Periodic Intra-Ensemble Knowledge Distillation](https://arxiv.org/abs/2002.00149) shares useful knowledge across an ensemble. Ensemble members can have different knowledge and costs. A single athlete teaching from its history makes a narrower claim.

Select a teacher on fresh **training** resets by legal passes, then legal prefixes and a declared tie rule. Keep the no-training rollback in the comparison. Selection can be lucky, particularly with a few bar arrangements. A win over the last policy and a draw with rollback is evidence for selection. To support improvement we need something useful beyond that selected teacher.

### EMA and multi-timescale teachers

[SelfBC](https://arxiv.org/abs/2408.02165) uses a moving reference in offline RL. [EMAgnet](https://arxiv.org/abs/2606.23995) studies parameter averaging in policy-gradient self-play. Neither establishes that EMA preserves a skill abandoned several million actions ago. A teacher updated as θ̄ ← β θ̄ + (1 − β) θ follows its student. With β = 0.99 per update, only about half of a parameter's old contribution remains after 69 updates. Averaging parameters also differs from averaging action distributions.

A sensible test keeps an immutable acquired-skill anchor, a fast EMA for the new task and an equal-cost one-step reference. Measure drift on a fixed old bank, new-state behaviour, action spread and actual task scores. Start with the unaveraged anchor. An EMA is cheap to maintain but can silently follow collapse.

## 3 · Acquisition from fragments and physical feedback

[Self-Imitation Learning, Oh et al., ICML 2018](https://proceedings.mlr.press/v80/oh18b.html) reinforces advantageous earlier experience with an off-policy actor-critic objective. [Episodic Self-Imitation with Hindsight](https://arxiv.org/abs/2011.13467) uses whole episodes with sample selection. [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) relabels achieved goals. [Advantage-Weighted Regression](https://arxiv.org/abs/1910.00177) and [AWAC](https://arxiv.org/abs/2006.09359) provide routes to weighting previous actions by estimated utility. Their value estimates, replay assumptions and update rules differ. Treating a legal clearance as an imitation label is a simpler project-specific surrogate.

For our [historical screen](HIGHLIGHTS.md), two of four students produced no legal winner in **216** training attempts each. Legal jump segments were still available. We recorded attempts from before takeoff through a stable landing, retaining only the consecutive legal prefix. This avoids labelling the entire failed trajectory a success. It still overrepresents first obstacles and can reward a high jump that destroys the approach to the next one. It contains no corrective action for a state the athlete never survived. A causal question is whether starting a new branch *before* the mistake can supply that action.

[Go-Explore](https://arxiv.org/abs/2004.12919) separates returning to a promising state from searching beyond it. [PASIST](https://arxiv.org/abs/2503.03476) studies self-selected quadruped motion with incomplete demonstrations and explicit pose objectives. These suggest trying a short restart near a difficult landing. Require exact physical continuation, including contact history and any sensor memory. A saved picture of the joints is insufficient. In our implementation a replay from reset with an identical prefix is often simpler to audit. Start interventions far enough back to change the launch. Score the next **and following** obstacles. Always retest from the start line.

### What stronger locomotion systems actually add

| Evidence | Transferable idea | Important difference here |
|---|---|---|
| [Robot Parkour Learning](https://arxiv.org/abs/2309.05665), [Extreme Parkour](https://arxiv.org/abs/2309.14341), [Humanoid Parkour Learning](https://arxiv.org/abs/2406.10759) | Terrain exposure, perception and the action needed before the obstacle are part of skill acquisition. | Our planar athlete already receives range readings. Test earlier range and post-landing cues separately before increasing network depth. |
| [SoloParkour](https://arxiv.org/abs/2409.13678), [Parkour in the Wild](https://arxiv.org/abs/2505.11164) | Privileged experience or specialist policies can help train one controller for diverse terrain. | A task-specific teacher and an engineered sensor package have costs. Compare queries and demonstrations with identical student inputs. |
| [Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034), [Teacher Motion Priors](https://arxiv.org/abs/2504.10390) | Hidden environmental effects can be inferred from recent experience or used to train motion priors. | Our announced drive interval gives an observable warning. An unannounced interval would be a different information problem. |
| [MARCH](https://arxiv.org/abs/2606.10288), [Perceptive Humanoid Parkour](https://arxiv.org/abs/2602.15827) | A reference plan or suitable motion fragment can make precise footholds learnable. | No human references enter our experiments. Our equivalents are the athlete's own poses, verified successes and simulator alternatives. |
| [DeepMimic](https://arxiv.org/abs/1804.02717), [ASE](https://arxiv.org/abs/2205.01906), [HuMBLE](https://arxiv.org/abs/2610.10489) | Motion data and learned priors help shape coordinated movement. | Aesthetics and a valid legal finish are different goals. Buying a motion prior would change the research question. |

**Privileged self-teaching** has two forms. During training, a teacher might have better sensors or might know the outcome of an alternative. Our archived specialist has more measurements than an Academy student, so its lessons to a different student demonstrate **assisted acquisition**. An athlete comparing two ages of its *own* policy can instead use retrospective feedback without exchanging weights between careers. Evaluate both with unassisted students. A high score of the privileged teacher alone says little about deployment.

## 4 · Improve past the teacher

### Student-driven learning with a reward

[Kickstarting Deep RL](https://arxiv.org/abs/1803.03835) combines ongoing RL with transfer in DMLab. [Proximal Policy Distillation, Spigler, TMLR 2025](https://spigler.net/giacomo/files/spigler_tmlr25.pdf) is unusually relevant. Its Eq. 2 uses a clipped PPO surrogate and a teacher KL term on **student** rollout states. The paper reports that ordinary student-driven distillation learned faster in its MuJoCo comparisons and that final performance was similar. A mandatory baseline here is therefore student-driven imitation alone. The paper's coefficient study also motivates checking whether close imitation prevents improvement.

For recorded raw action a, current student π and collection policy π₀, let ρ = π(a|s)/π₀(a|s). Our [two-age experiment](SPRINT.md) minimizes

```text
− E[min(ρ A, clip(ρ, 1−ε, 1+ε) A)]
+ λ E[KL(teacher || π) max(ρ, 1−ε)]
+ 0.5 E[(V − return)²].
```

The second max supplies a **lower** bound. It has no upper cap. Detaching the ratio would change the gradient. The historical teacher supplies both its mean and exploration spread, in contrast to the Memory Coach's fixed means on old observations. Check against a zero-KL-weight PPO update, an ordinary KL anchor and a copy-only learner. The teacher is fixed, the independent critic is fresh and outcomes come from the student. Gradient norm clipping across actor and critic can still couple their step sizes. Exact recovery of the teacher cannot count as surpassing it.

[ReOPD, Yan et al., preprint dated 16 December 2026](https://arxiv.org/abs/2612.26675) shifts the balance between imitation and environmental feedback and checks update agreement in manipulation. [ROAD-VLA](https://arxiv.org/abs/2606.25800) constructs privileged guidance using estimated advantages at the action level. Both are closer to embodied credit assignment than an analogy involving verbal feedback alone, although their action representations differ from a six-dimensional Gaussian. A follow-up could gate imitation when a verified alternative is better. A noisy instantaneous critic is weak evidence for overriding a stable takeoff.

### Counterfactual decisions and feedback

[Expert Iteration](https://arxiv.org/abs/1705.08439) uses search as a source of better targets in games. [Local Search for Policy Iteration in Continuous Control](https://arxiv.org/abs/2010.05545) studies policy improvement with additional model computation. [Model Predictive Control via On-Policy Imitation Learning](https://proceedings.mlr.press/v211/ahn23a.html) links control and querying a planner. [Rollback](https://arxiv.org/abs/2610.36068) studies branching from earlier decisions in learned world models. Here MuJoCo can replay a course exactly under each permitted disturbance. The costs are real simulator calls. No fitted transition model is required.

[Hübotter et al., Reinforcement Learning via Self-Distillation, ICML 2026](https://proceedings.mlr.press/v306/hubotter26a.html) condition a teacher on feedback unavailable to the deployed student in reasoning and tool-use settings. [Self-Distillation Fine-Tuning](https://arxiv.org/abs/2601.19897) also uses a better-informed model in a demonstration context. Neither finding establishes a benefit for a biped. Our rival receives **numerical information about its own unrealized choices**. Its update is closer mathematically to a regularized improvement target motivated by [MPO](https://arxiv.org/abs/1806.06920). We call this SDPO-inspired, with our own stopping rule and no language model.

For each reset, list the runner distance after committing now and the expected distance after waiting under the current rival. A smaller distance favours the rival. A temperature τ in metres determines how much the teacher tilts the student's announcement odds.

```text
teacher log-odds = student log-odds + (distance if wait − distance if announce) / τ.
```

A positive difference favours announcing. Integrate waiting from the deadline backwards. Freeze the target between updates. Weight each decision by the probability of still being able to choose. An alternative regresses directly onto the best timing in hindsight, which can be discontinuous and impossible to infer from current posture. Also differentiate the exact expected distance on the same finite table. If that works as well, the advantage is better explained by feedback access. A teacher with no tilt supplies zero directional gradient. A fixed clock and shuffled assignments test whether sensors and matching each reset matter.

For a body, the counterpart is a short menu of **its own** prior controllers, applied to an identical prefix. A legal but slow jump may be dominated by a lower, faster successful attempt. Distil these branch choices only if they outperform preselected fixed mixtures on separate starts. The oracle uses future information and cannot be entered in the competition.

### Repeated generations and compression

[Born Again Neural Networks](https://arxiv.org/abs/1805.04770) motivates retraining an equally sized student in supervised learning. [ITER](https://arxiv.org/abs/2006.05826) studies how transient targets can affect representations and generalization in RL. [Phasic Policy Gradient](https://proceedings.mlr.press/v139/cobbe21a.html) separates auxiliary learning from policy optimization. A generational control should reset a student and its critic, supply an identical practice budget to simple continuation and preserve the old actor until validated. A generation using the same targets and architecture may merely copy its limitations.

[RISE](https://arxiv.org/abs/2609.05295) extrapolates from a model's own learning direction in language post-training. Opposite movement along a small weight displacement can destabilize a contact-rich limit cycle. Treat extrapolation as a risky screen, test the interpolation first and retain every result. [One-Step Flow Policy](https://arxiv.org/abs/2603.12480), [DiPLO](https://arxiv.org/abs/2610.24847) and [WAM-Policy](https://arxiv.org/abs/2611.24011) illustrate other meanings of self-distillation, including faster generation and removing privileged conditioning. The present controller already computes a small mean network. Reducing the number of action-generation steps is unlikely to fix a missed landing.

## 5 · Consolidation and adversarial practice

[Progressive RL with Distillation for Multi-Skilled Motion Control](https://arxiv.org/abs/1802.04765) studies distillation into continuous-control policies. [Distral](https://arxiv.org/abs/1707.04175) studies sharing across tasks. [Teaching a Robot Dog New Tricks](https://arxiv.org/abs/2610.10601) combines task teachers in a quadruped setting. [Self-Composing Policies](https://arxiv.org/abs/2506.14811) and [DaCoRL](https://arxiv.org/abs/2209.00347) offer modular or context-conditioned alternatives. A command bit is already available in our Academy. Giving it a separate readout costs only 390 parameters. A full second network is a powerful baseline. Both preserve movement by construction if they route moving requests to the same frozen weights. That property alone supplies no evidence of learned generalization.

[Robust Adversarial RL, Pinto et al., ICML 2017](https://proceedings.mlr.press/v70/pinto17a.html) trains opposing agents. [Robust RL using Adversarial Populations](https://arxiv.org/abs/2008.01825) motivates testing diversity beyond a single opponent. [Replay-Guided Adversarial Environment Design](https://arxiv.org/abs/2110.02439) suggests concentrating on challenges a policy can learn from. [Dynamic Context Scheduling](https://arxiv.org/abs/2608.20799) explores changing contexts during training with static evaluation. We explicitly score reactions to a warning, weakening, restoration and the following two seconds in dynamic races.

**Combination worth testing.** After the one-sided rival study, train a *separate copy* of the runner against an opponent pool fitted only on practice conditions. Cross attack timing (matched shuffled versus responsive) with clean-skill anchoring (off versus on). Match the number of commands, opportunities for exposure, severity and prior parent. Evaluate new opponents, non-adversarial times and clean running. Complementarity requires the interaction, plus absolute reliability and no unacceptable loss on clean races. A one-sided attack on frozen athletes does not demonstrate that robust training works.

## 6 · Which investment is justified?

Costs below are relative to current infrastructure. “Small” means replay or one extra actor evaluation per example. “Moderate” requires additional live collection or several sweeps. “Large” requires another substantial learner, many branches or a population. Implementation effort includes integrity checks.

| Approach | Best use and limiting factor | Simulation / compute | Effort | What an audience could see |
|---|---|---|---|---|
| Early anchor vs recent | Retention. May protect standing by suppressing movement. | No extra training simulation, additional forward and backward rows | Low | One body, stop and run commands |
| Best checkpoint | Improvement baseline. Selection consumes fresh practice starts. | Small sweep, zero updates for rollback | Low | The older athlete beats its future self |
| Legal clips, wins, all actions | Acquisition when progress is rare. Local wins can conflict. | Moderate harvesting, small supervised fit | Low | Freeze-frame the last good landing |
| Student-state queries | Acquisition and consolidation. Requires capable teachers on errors. | Moderate new paths plus one label per step | Medium | Teacher steps out of the race |
| PPD and copy-only | Improvement with reward. Strong imitation can cap the learner. | Matched PPO rollouts, teacher and KL per batch | Medium | Comeback versus record attempt |
| Selective replay | Retention of multiple skills. Monitor bias and forgetting. | Moderate probes, fixed memory quota | Medium | A neglected skill triggers extra practice |
| Conditional heads | Consolidation with distinguishable commands. Counts extra weights. | Small at deployment, separate practice needed | Low | Press stop, then race |
| EMA or moving teacher | Short-term stability. Long absences erode the reference. | Small weight copy and extra forward pass | Low | Side-by-side drift, weaker stage appeal |
| Privileged sensing | Acquisition. Teacher information may be impossible to infer. | Moderate if teacher exists, large otherwise | Medium | Remove the enhanced sensors |
| Feedback-conditioned timing | Improvement with exact returns. Hindsight cannot be sold as a live action. | 21 simulations per reset, fast parallel fitting | Medium | Audience chooses before seeing all 21 endings |
| Physical branching | Acquisition and improvement. Rare success may leave no useful branch. | Moderate to large, full trajectory verification | High | Switch between two ages at the same state |
| Generations or extrapolation | Improvement and representation renewal. Risk of regressions and extra selection. | Large if retraining from scratch | Medium | Defending champion versus apprentice |
| Specialist fusion | Consolidation. Independent teachers require separate expertise. | Large if teachers must be trained | High | A single athlete takes several events |
| Rival plus clean-skill teacher | Robustness. Overfitting one opponent can mimic progress. | Large two-factor experiment | High | Live attack followed by a clean rematch |
| Diffusion, motion priors and learned models | New embodiments or control models. Weak fit to the current bottleneck. | Large new data and models | High | Visually appealing, weak attribution under the current budget |

Our first choices are the **matched Memory Coach**, **own-history screen**, **student-state queries**, **PPD comparison** and **counterfactual rival**. Together they test whether the teacher has useful information, whether it reaches the relevant states and whether the student beats a cheaper deployment rule. Their conclusions must stay separate.
