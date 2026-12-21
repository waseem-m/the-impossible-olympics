# The Olympic Academy

**Which coach would you hire?** One biped has 12.58 million decisions to learn a 24 m race. It must jump three solid hurdles without touching any of them and finish upright within 12 seconds. Spend every step racing, raise the bars gradually, or send the athlete to school first?

[Open the study PDF](../output/pdf/Academy_Study.pdf) · [Watch the five films](classroom/index.html) · [Explore the grades](classroom/Report_Card.html) · [Play live](DEPLOYMENT.md) · [Run the checks](REPRODUCE.md)

Open the HTML files from a downloaded or extracted copy. Keep adjacent folders together. The offline players need a browser. The live games require the project's Linux Python environment and SDL2. Everything here uses development starts. The original championship and its evaluation data are separate.

## Try it with an audience

| Activity | What to do |
|---|---|
| [Vote before the reveal](classroom/index.html) | Pick one of the five main coaches. Watch **Graduation Day** and reveal how often the class actually passed. A heat can end without a winner. |
| [Run the actual 24 m final](DEPLOYMENT.md#the-24-m-final-and-two-clocks) | In a combined checkout run `extras/academy/play`. Change the lineup and use R for a new start. C compares two versions of the time cue. |
| [Teach the runner to stop](classroom/Academy.html) | Press 2, then move either training slider. Did the student fall or walk away? The recorded lesson player covers seven tasks and 441 trials. |
| [Judge a disputed finish](classroom/Jury.html) | Watch the paired finish, vote and inspect individual landings at 2 ms resolution. The [quiz](JURY.md) deliberately selects examples by outcome. |
| [Build a new exhibition](https://github.com/waseem-m/the-impossible-olympics/tree/main/extras/arena_runtime) | Run `extras/arena_runtime/play`. Choose compatible checkpoints and edit the track, start, physics and schedule. Change the world during the race. At the bell compare the same start without audience changes. |
| [Compare any two coaches](classroom/Report_Card.html#finish) | Count consecutive legal jumps and wins on the same starts. Drag the cursor to inspect legal arrivals by time. Changing the cursor leaves every score unchanged. |

Both live programs compute policy actions and MuJoCo physics during play. The [recorded Arena](https://github.com/waseem-m/the-impossible-olympics/blob/main/extras/arena_live/Arena.html) remains a separate offline fallback.

## What we changed

[Seven timetables](timetable.py) share one Gaussian PPO architecture, body, set of practice rewards and total number of decisions. A fixed timetable prevents struggling students from receiving extra practice. Within each training seed, all seven start from identical weights. We grade the final checkpoint even when an earlier one looked better.

* **Direct** gets 128 units of full races. **Progressive** gets 32 units of low hurdles, 32 medium and 64 full.
* **Academy** gets 4 balance, 8 push recovery, 16 running, 8 vertical jumps, 16 running jumps at markers, 12 low hurdles and 64 full races.
* **Mixed** shuffles the same doses with four race units reserved for the end. **Refreshers** returns to earlier tasks during race practice. **Running first** moves the flat track ahead of the station lessons. Each matches Academy's total decisions per lesson.
* **No vertical** spends the eight vertical units on moving jumps. It tests the cost of one substitution.

A unit is 98,304 decisions, including unsuccessful attempts. The [prospective plan](PROTOCOL.md) specifies the four primary comparisons, selection rule, controls, costs and inference. [Pilots](PILOT_RESULTS.md) selected a common starting rate of 0.00022. Direct receives twice as much full-event practice as each prepared student. This is part of the equal-budget question. We also measure equal amounts of target practice, which costs the prepared students more total experience.

## What happened?

**Direct practice led at graduation.** The best observed rate was still only 6.51%. If the question is how to train a reliable competition hurdler, every coach fell short. If the question is what helps a learner get started, the answer changes.

| Coach | Legal finishes / 1,536 | Rate | Students with a legal finish | Difference from Direct in percentage points |
|---|---:|---:|---:|---:|
| Direct | 100 | 6.51% | 10/16 | Reference |
| Progressive | 79 | 5.14% | 11/16 | −1.37 [−7.95, +5.22] |
| Academy | 8 | 0.52% | 2/16 | −5.99 [−11.08, −0.90] |
| Mixed | 35 | 2.28% | 8/16 | −4.23 [−9.36, +0.90] |
| Refreshers | 30 | 1.95% | 4/16 | −4.56 [−10.49, +1.38] |
| No vertical | 7 | 0.46% | 2/16 | Secondary substitution |
| Running first | 37 | 2.41% | 6/16 | Secondary order test |

The [primary comparison](evidence/summary/primary.csv) uses **16 independent training seeds**. Each supplies 96 common graduation starts. The four paired Student intervals use 98.75% coverage each, with a Bonferroni family correction. Only the Academy deficit excludes zero. Its sign-flip test gave Holm-adjusted p = 0.0195 under a symmetric null. Its crossed bootstrap interval was −11.26 to −1.63 points. None of the alternatives met the planned improvement rule. With many zeros and few seeds, the remaining intervals still allow meaningful differences.

**Winning and running fast.** Direct won 100 head-to-head races against Academy. Academy won seven. Neither qualified in 1,429. They both qualified just once, too little evidence to rank their speed. All seven schedules together produced zero legal finishes on the 5,376 longer seven-bar trials. [Every pairing](evidence/summary/head_to_head.csv) and [all skill tests](evidence/summary/cells.csv) are available, including failed starts.

### What carried over?

All intervals below are descriptive 95% intervals over the paired seeds. These comparisons answer different questions from the equal-budget test.

* **Did school cost too much race practice?** After 64 full-event units Direct had 54 passes. Academy had eight after the same number of full-event units plus 64 units of preparation. That gap was −2.99 points [−5.37, −0.61]. Training age and learning rate still differ. This comparison alone cannot identify the reason for the deficit.
* **Do easier hurdles help a new learner?** In [112 separate training branches](evidence/transfer/actors.csv), we transferred just the network for the action means. We reset the critic, optimizer and action spread. During 1.57 million additional race decisions the Progressive starting point improved average legal success by 1.69 points [0.35, 3.04] over fresh weights. Academy's difference was 0.02 [−0.27, 0.31]. This is the area under the learning curve divided by the added budget. It excludes the cost of the earlier lessons.
* **Should a runner learn to jump in place?** After 28 identical units, allocate the next eight to stationary or moving jumps. The stationary lesson improved the vertical test by 21.6 points but hurt flat running by 25.8 points relative to the moving lesson. At graduation the groups earned eight and seven race passes. The substitution changes both kinds of practice. No vertical also never trains on the vertical cue.
* **Does lesson order matter?** With the same total practice on each skill, Running first exceeded Academy by 1.89 points [−0.32, 4.09] at graduation. The uncertainty and the number of secondary questions make this a lead for further study.

### Forgetting, retention and negative transfer

**All 16 Academy students mastered balance. Thirteen later showed severe loss.** A student had to pass at least 18 of 24 trials at the end of the lesson, then drop at least 12 passes and finish at six or fewer. With the stricter acquisition rule of two consecutive regular tests at or above 75%, nine of 12 later met the loss criterion. The [per-skill records](evidence/summary/retention.csv) distinguish acquired skills from never-mastered ones. No Academy or Refreshers student mastered moving jumps or low hurdles under the block-end rule.

* In a [separate command test](ADDITIONAL_CHECKS.md), Academy passed 378 of 384 stay requests just before running practice and 70 immediately after. On 216 of the later trials the student remained upright but left the zone. At graduation seven pairs passed both stay and go. All seven came from one training seed. The [cue audit](CUE_AUDIT.md) shows why a response to a signal does not prove that the policy learned its meaning.
* With Refreshers, 12 of 16 students lost balance mastery. The six-skill graduation mean was 1.91 points higher than Academy's [−5.45, 9.27]. In the [16 two-unit blocks containing balance](evidence/summary/refreshers.csv), four students improved immediately, three worsened and nine tied. Those blocks each included a second lesson and occurred at different times.
* When learning to stand again, Academy graduates averaged 58.0% across the extra practice budget, Direct graduates 22.9% and new actors 80.1%. Academy beat Direct by 35.1 points [14.2, 56.0] but trailed new actors by 22.1 [6.8, 37.3]. This is evidence of **negative transfer relative to a fresh start** in this short training window. The drop in a behavioural test cannot establish erasure of a skill from the network.

### What limits the conclusion?

Only one biped, reward scheme, policy family and budget were studied. In four [rate sensitivity blocks](ADDITIONAL_CHECKS.md) Progressive led Direct by 6.5 points at 0.00022 and trailed by 2.9 at 0.00034. These four blocks share initializations with the main study. Across all 112 primary students the mean motor spread shrank from 0.50 to 0.044. About 32% of scalar action samples exceeded the execution bounds over training. The [exploration measurements](REPRODUCE.md#exploration-diagnostics) cannot tell us whether a different exploration schedule would help.

A second geometry check agreed on all 10,752 graduation trials at 2 ms resolution. One secondary Running first clearance showed a sub-millimetre overlap during a separate interpolation test. Retaining the planned rule gives 37 finishes. Requiring the extra check would give 36. [See the precise timing and sensitivity](VALIDATION.md#one-borderline-finish).

## Which example belongs on stage?

Use one or two of the following in a 15-minute presentation. The main film and command demonstration used [starts specified before the first graduate](CAST.md). Keep the other activities available for questions.

| Film | What it teaches |
|---|---|
| [Flight School](films/Flight_School.mp4) | The pilot learner jumps, falls, then sticks the landing. The other 23 trials explain why one spectacular jump can mislead. |
| [Red Light, Green Light](films/Red_Light_Green_Light.mp4) | Identical starting body, two commands. Follow the same student from first balance practice through graduation. |
| [Graduation Day](films/Graduation_Day.mp4) | The first three coaches race on one preassigned start. The first hurdle gets its own close-up before the full cohort appears. |
| [The Lane Swap](films/The_Lane_Swap.mp4) | Change the other runners and watch a repeated lane match exactly. In this exhibition, athletes neither sense nor physically affect each other. |
| [The Second Clock](films/The_Second_Clock.mp4) | Same actor and physical deadline, different cue. In [2,688 new pairs](CLOCK_RESULTS.md), normal cues gave 89 legal races and slower cues 52. Only three pairs passed both. This exploratory follow-up cannot explain every failure on a longer course. |

[![The same runner sees two different time signals at the first bar.](classroom/Clock.jpg)](films/The_Second_Clock.mp4)

**A possible 15-minute cut.** Spend one minute voting and two defining the event, hidden state, observations and legal jumps. Give Gaussian exploration, the value baseline and PPO clipping three minutes. Spend three minutes on the race, paired results and uncertainty. Allow two minutes for the command test, two for a live change and its same-start replay and two for limitations and questions. Use the [recorded crowd experiment](https://github.com/waseem-m/the-impossible-olympics/blob/main/extras/arena_runtime/films/The_Crowd_Experiment.mp4) if the live display fails.

## Methods and audit trail

The [project boundary](../../METHODOLOGY.md) includes both Haifa semesters, ACML and attributed course-linked material. [Gaussian actions, actor–critic, PPO and GAE](../METHODS.md) are course methods. The [curriculum design, transfer controls and retention measurements](RATIONALE.md) draw on external research. MuJoCo, contact auditing, SDL, FFmpeg, parallel workers and uncertainty calculations support the comparison. No external learned controller or demonstration supplies a training target.

The [compute log and interrupted restart](COMPUTE.md), [exposure ledger](evidence/confirm-ledger.csv), [native geometry checks](VALIDATION.md), [full exam data](evidence/confirm.npz), [secondary effects](evidence/summary/secondary.csv), [controlled restarts](evidence/transfer/contrasts.csv) and [common-rate sensitivity](evidence/rate-test/paired.csv) accompany the analysis. See [reproduction](REPRODUCE.md) for exact commands, compact packaging and conditions for byte-level checks. Training archives and full-resolution masters stay outside Git.
