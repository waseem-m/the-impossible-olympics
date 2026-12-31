# The Impossible Olympics

**How fast and reliably can a learned policy run when the world changes mid-stride?**

Waseem Mousa and Doaa Kaadan · University of Haifa · Introduction to Reinforcement Learning

[**Course report (20 pages)**](docs/reports/Impossible_Olympics_Report_20p.pdf) · [Extended report (32 pages)](docs/reports/Impossible_Olympics_Report_32p.pdf) · [**Run and reproduce**](submission/README.md) · [Agent code](finals/learning.py)

In MuJoCo, a robotic Cat and a Biped learn to drive six motors. In **running**, the ground can turn slippery, gravity can drop or a motor can weaken. In **hurdles**, the next obstacle can be higher or closer than expected. Select either image to open a recorded race.

<table>
<tr>
<td width="50%"><a href="extras/tier1/films/cat-medley.mp4"><img src="docs/tier1/running.jpg" alt="Three robotic cats on a lunar track in the Tier 1 medley"></a><br><b>Running under changing physics</b></td>
<td width="50%"><a href="extras/tier1/films/biped-field.mp4"><img src="docs/tier1/hurdles.jpg" alt="Three bipeds race on a track with a shifted middle hurdle"></a><br><b>Hurdles of varying height and spacing</b></td>
</tr>
</table>

## Try it from a clone

```bash
git clone https://github.com/waseem-m/the-impossible-olympics.git
cd the-impossible-olympics
python3 submission/check_results.py
```

That check needs only the Python standard library. It recomputes selected results from the committed evidence. To train and race on Linux x86-64 with Python 3.12 and a CPU, continue in the same directory.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c submission/constraints-cpu.txt torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -c submission/constraints-cpu.txt -r extras/requirements.txt
./submission/run train       # Two rounds from random initialization, then reload and race
./submission/run verify      # Check evidence and simulate all four events with frozen policies
```

Run `./submission/run train --full` to repeat the five-seed PPO comparison. The [reproduction guide](submission/README.md) maps commands to report tables, explains the training loop and gives expected outputs and limitations. For an offline introduction, open [the classroom show](docs/tier1/START_HERE.html) locally. With SDL2 and a desktop, run `./extras/tier1/play` for an interactive race.

## What did the athletes learn?

| Question | Result and scope |
| --- | --- |
| Which agent learned to run? | In the [12.8-second Cat comparison](finals/generated/tables/algorithm_seed.csv), PPO averaged **40.68 ± 3.25 m** across five training seeds. REINFORCE averaged **9.06 ± 4.20 m**. PPO reused each rollout for more updates. |
| Does changing physics during practice always help? | In [five 20-second switching events](docs/rl-study/running-test.md), Earth-only Cats led on distance at **103.76 m**. With weak drive for the entire race, they averaged only **0.47 m**. Distance alone can reward inverted motion. |
| Which hurdler would we enter? | In [corrected 48 m races](docs/rl-study/corrected-replication/README.md), Mix2-C finished **271/288** ordinary courses to Living’s **206/288**. On hard courses it finished **91/144** to Living’s **95/144**. We found no overall champion. |

The [Olympic Academy](extras/academy/README.md) explores curriculum learning. We also tested [training against rivals](docs/rl-study/hurdle-test.md#living-hurdles) and [self-distillation](docs/rl-study/hurdle-test.md#can-the-cat-learn-from-its-previous-self). In one Cat career, advice from an earlier policy helped recover lost performance. Simply rolling back to that policy remained competitive.

## Repository map

| Start here | Contents |
| --- | --- |
| [submission](submission/README.md) | Reproduction commands, tests, code walkthrough and evidence boundaries |
| [finals](finals/COURSE.md) | Original Cat environment, PPO and policy-gradient comparisons |
| [extras](extras/) | Biped and Cat extensions, hurdles, rivals, [Tier 1 protocol](extras/tier1/PROTOCOL.md) and [corrections](extras/correction/README.md) |
| [Research record](docs/rl-study/index.md) | [Athlete lineage](docs/rl-study/athletes.md), [frozen-athlete audit](docs/athlete-audit/README.md) separate from Tier 1, [historical roadmap](ROADMAP.md) and [archive](docs/ARCHIVE.md) |

[Contributing](AGENTS.md) · [Methods](METHODOLOGY.md) · [Simulation and artwork credits](finals/CREDITS.md) · [Extension credits](extras/CREDITS.md)
