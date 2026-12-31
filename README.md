# The Impossible Olympics

**Can an AI athlete still compete when the rules of the race change?**

Robotic cats and bipeds learn to run and jump in MuJoCo. Then the track loses grip, gravity drops, a leg weakens, or the next hurdle comes sooner than expected. This University of Haifa reinforcement learning project tests what the athletes can handle after training.

<table>
<tr>
<td width="50%"><a href="extras/tier1/films/cat-medley.mp4"><img src="docs/tier1/running.jpg" alt="Three robotic cats on a lunar track in the Tier 1 medley"></a><br><b>Running under changing physics</b></td>
<td width="50%"><a href="extras/tier1/films/biped-field.mp4"><img src="docs/tier1/hurdles.jpg" alt="Three bipeds race on a track with a shifted middle hurdle"></a><br><b>Hurdles of varying height and spacing</b></td>
</tr>
</table>

[Watch the classroom show](#watch-or-run) · [Course paper](docs/tier1/Report.pdf) · [Research report](docs/rl-study/README.md) · [Roadmap](ROADMAP.md) · [Archive](docs/ARCHIVE.md)

## Athletes and events

**Blitz**, **Atlas**, and **Jolt** are the original Cat sprinters. Blitz practised on Earth, Atlas faced a different law between races, and Jolt faced switches during races. **Vault** is a Cat hurdler. **Spring** is a two-legged hurdler. Tier 1 uses separate matched Cat and Biped cohorts for the running comparison. [Roster and checkpoint lineage](docs/rl-study/athletes.md)

The five classic running events are **Earth Dash**, **Moon Bounce**, **Butter Track**, **Sleepy Leg**, and **the Medley**. Tier 1 expands these ideas into nine 20-second tests, including both sustained disturbances and mid-race switches. Hurdle races vary bar height and spacing on Earth. The fastest legal finish wins. The earlier [swimming exhibition](demo/films/race-pool.mp4) explores how the reward determines what an athlete learns to do.

## What we tested and found

The athletes learn continuous motor control with **PPO**. The **Olympic Academy** tests **curriculum learning** by comparing staged skill practice with direct hurdle practice. We also train rivals to choose interventions and test **self-distillation**, where a policy learns from an earlier version of itself. [Olympic Academy](extras/academy/README.md) · [Methods and controls](docs/rl-study/methods.md)

| Experiment | Tier 1 result |
| --- | --- |
| **Running under changing laws** | The Earth-only Cats led the five changing events at **103.76 m** on average. With a weak motor for the full race they averaged **0.47 m**, versus **60.00 m** after varied practice with one law per race. The Bipeds fell too early to qualify for the timing-rival comparison. [Running results](docs/rl-study/running-test.md) |
| **Hurdle height and spacing** | Moving the middle bar by 50 cm cut Spring’s legal finishes from **92/96 to 69/96**. Vault finished **62/96** before and after the height change, but **46 individual verdicts flipped**. [Hurdle results](docs/rl-study/hurdle-test.md) |
| **Cat self-distillation** | In one selected Cat career on familiar courses, continued PPO finished **61/384**, PPO with earlier-policy advice **273/384**, and copying **291/384**. Rolling back to the frozen earlier policy gave **75/96** with no further training. Neither learned method established an advantage over rollback. [Cat recovery results and controls](docs/rl-study/hurdle-test.md#can-the-cat-learn-from-its-previous-self) |
| **Practising against learned rivals** | The matched comparisons were inconclusive about whether rival practice improves ordinary race performance. [Timing rivals](docs/rl-study/running-test.md#can-a-rival-teach-better-timing) · [Living Hurdles](docs/rl-study/hurdle-test.md#living-hurdles) |

## Watch or run

**Presentation laptop.** Run `./extras/stadium/play` for one fullscreen application with Live Arena, Population Arena replays and Beat the Rival. The [Stadium guide](extras/stadium/README.md) covers the guided tour and the local research archives it needs.

**Watch offline.** Clone or download the repository, keep its folders together, and open [`docs/tier1/START_HERE.html`](docs/tier1/START_HERE.html) locally. It opens the ten-minute show, study exercises, and recorded examples. For a single clip, use the GitHub download button on either image’s film page. [Classroom guide](docs/tier1/README.md)

**Play live.** On Linux, follow the [Python 3.12 and SDL2 setup](extras/tier1/COURSE.md#2-run-the-physical-simulation-and-checks). Run this command from the repository root.

```sh
./extras/tier1/play
```

Use **B** to switch body, the **arrow keys** to choose a race, and **Space** to start. The live Arena computes fresh trajectories with frozen policies.

**Watch a population learn.** The [Population Arena](extras/population/README.md) replays training histories, audience-designed courses and critic-width comparisons on the research laptop.

## Find the evidence

- [Frozen-athlete performance audit](docs/athlete-audit/README.md) is a later development benchmark of existing checkpoints. Its common leaderboard and Cat fall-aware pilot are separate from the locked Tier 1 studies.

- [Results and protocols](docs/rl-study/index.md) · [Tier 1 per-seed scores](extras/tier1/evidence/tables/scores.csv) · [Reproduction and checks](extras/tier1/COURSE.md)
- [Earlier championships, specialist films, and Olympic Academy](docs/ARCHIVE.md) · [Course methodology](METHODOLOGY.md)
- [Contributing](AGENTS.md) · [Simulation and artwork credits](finals/CREDITS.md) · [Extension credits](extras/CREDITS.md)
