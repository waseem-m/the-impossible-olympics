# Would you race against your earlier self?

**The Impossible Olympics · 15 minutes · December 31**

[Full scientific audit](AUDIT.md) · [Student guide](https://github.com/waseem-m/the-impossible-olympics/blob/a4abaabb81eea8f808737ebe48c01f2463e7a330/docs/rl-study/README.md) · [Blind Medley film](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/films/The_Blind_Medley.mp4) · [Three-course results](evidence/tables/board.csv)

## Run of show

**0–2 · Vote before the start.** Three versions of the same biped line up. Orange has lost its physics gauge. Purple learned without a gauge from an earlier version that could read it. Cyan still sees the current law. No warning, one pose. Take a show of hands. Play all 37 seconds, including the aggregate cards. Ask whether the class would rather stay upright or cover the most ground. **The film shows two frozen reference policies and a student.** Its matched PPO control appears on the results card.

**2–5 · Why PPO?** Show a change in one leg. The hidden physical state includes the actual motor strength. The student's observation contains body motion, time and its own recent actions. A Gaussian policy lets it try continuous commands. The critic estimates the value of a state. Advantages tell us which sampled commands worked better than expected. PPO clips the incentive for moving too far from the policy that collected the data. That does not guarantee improvement. Show [the original cat comparison](https://github.com/waseem-m/the-impossible-olympics/blob/a4abaabb81eea8f808737ebe48c01f2463e7a330/docs/rl-study/curves.md#cat-algorithm-comparison). Five matched runs per method gave PPO 40.68 m versus 9.06 m for the strongest alternative after 786,432 decisions. The optimizer costs differed. Explain the added lesson in one sentence. *On the student's own states, ask what its earlier, better-informed self would do, and penalize disagreement during training.*

**5–8 · Can practising standing improve a race?** Ask the class how to spend 12.58 million motor decisions. In the [locked study](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/RESULTS.md), a stored standing teacher kept 384/384 balance tests at graduation, versus 90 for the uncoached curriculum. Legal finishes required three clean jumps, stable landings and a 24 m finish. On [three new panels](figures/memory.png) Coach gained 8.83 percentage points over the same schedule without coaching. Direct had twice their racing practice. Coach’s race advantage over Direct or Progressive remains unproven. Keep the [empty-track cue surprise](https://github.com/waseem-m/the-impossible-olympics/blob/3d9edc3fd161a6a56578b42a4b1fbceb459de5c3/extras/cues/COHORT.md) for questions. Adding the same virtual obstacles helped 24 graduates and hurt 45 under the short clock.

**8–11 · Which version of Spring would you enter?** Show [the checkpoint comparison](figures/selection.png). Reveal the inherited experience and extra sensors before comparing careers. On the same 288 trials Early finished 243 and Late 198. After eight paired practices, ordinary PPO averaged 65.84%, copying 83.90%, KL 84.03%, PPD 83.77%. Free rollback gave 84.38%. Show [the independent careers](figures/recovery.png). Four selected declines support a conditional recovery story. Six new specialist careers failed to learn enough by the scheduled early checkpoint to test that story. A weak earlier self can be a poor teacher.

**11–14 · Let the class cause a fault.** Have the audience pick a time for one motor disturbance. Keep their outcome. The [rival](https://github.com/waseem-m/the-impossible-olympics/blob/a4abaabb81eea8f808737ebe48c01f2463e7a330/docs/rl-study/results.md#timing-and-defence) wants to **reduce** distance. On a separate paired block it learned from alternative timings and cut Relay's mean from 37.69 to 36.30 m. Sampling actions reversed the advantage, 37.93 to 40.24 m. A fixed attack still worked better on Switch. Do not pool the two opponents or the training budgets.

**14–15 · Return to the vote.** On the [medley](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/README.md) the purple student survived 17/32 starts versus 0 for matched PPO, travelling 5.72 m farther (paired difference before rounding). Across all altered events it survived 59/128 versus 35 but travelled 1.10 m less. It gave up 10.33 m on Earth compared with its parent. It was already moving more cautiously before the switch. Ask the room to choose the objective again.

## What to defend

* **Confident.** Adding the old target preserved standing. It also helped one matched curriculum on the common race exam. Checkpoint selection materially changes rankings. An earlier controller can be an effective recovery target.
* **Preliminary.** Learning to combine motor responses without a gauge is promising on the medley. Two practices share one parent. Four selected declines are a small, conditional sample. Repeated races are observations of those athletes.
* **Avoid.** A universal PPO or PPD victory, a specialist-versus-Academy training ranking, an independent sample of thousands of learners, or a claim that faster adaptation caused the survival gain.
* **For publication.** Repeat the physics comparison across independent parents and fresh sequences. Control approach speed and swap controllers from identical poses and observation histories. For recovery, first demonstrate reliable early competence on independent specialist careers. Keep rollback and ordinary copying in every comparison.

**Ready for class.** The remaining questions limit the scope of the claims. No new fitting or evaluation is needed for this talk. Keep a downloaded screening copy available and use a live simulator only for the audience choice. Announce which is playing.

## Take the programme to class

Build the [offline player and portable ZIP](classroom.py) from the local Git objects. The script reuses the [original film room](https://github.com/waseem-m/the-impossible-olympics/blob/994e7443639db2e5754296dcd52d94d52110a7f3/extras/theatre/README.md). It puts the medley first, then the specialist comeback and the rival. Keep the empty-track film for questions. The four clips run for 2 minutes 49 seconds in total. The timing challenge and the transfer decision use recorded simulations. A live MuJoCo demonstration is a separate program.

Run from this repository's root. Use an ordinary non-shallow private clone with the revisions listed at the top of the script available locally. This includes the feature branches while the PRs are separate. The build uses Python 3.10+, Git, FFmpeg, ffprobe and Pandoc. Optional rehearsal uses Chrome in an isolated profile. Choose a new path.

```sh
python3 extras/standard/classroom.py Olympics --rehearse
(cd Olympics && sha256sum -c SHA256SUMS)
```

Copy `Olympics.zip` to the presentation machine and extract the entire folder. Open `OPEN.html` locally. Use 1–4 to register a class prediction, Space to play or pause, R to reveal the results, N and P to switch films. Reload to clear votes. The talks, films, report, plots, timing activity and audit work without a network connection. Detailed research source links require access to the private repository. The player preserves the original film results and distinguishes them from the later audit. No application server, Python installation or policy files are needed during playback.
