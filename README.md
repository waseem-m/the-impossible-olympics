# The Impossible Olympics

**How can a robot learn to run fast and keep its footing when the world changes mid-stride?**

Waseem Mousa and Doaa Kaadan · University of Haifa · Introduction to Reinforcement Learning

[**Course submission · V4.1 · 20 pages**](docs/reports/Impossible_Olympics_Report_20p.pdf) · [Run the code](submission/README.md) · [Check every table and figure](submission/EVIDENCE.md) · [Supplementary report · 32 pages](docs/reports/Impossible_Olympics_Report_32p.pdf)

A robotic Cat and a Biped each control six motors in MuJoCo. We study learning, generalization and robustness through two sports. Running changes gravity, grip or motor strength. Hurdles changes obstacle heights and spacing. Open either image for a recorded exhibition.

<table>
<tr>
<td width="50%"><a href="extras/tier1/films/cat-medley.mp4"><img src="docs/tier1/running.jpg" alt="Three robotic cats on a lunar track in the Tier 1 medley"></a><br><b>Running under changing physics</b></td>
<td width="50%"><a href="extras/tier1/films/biped-field.mp4"><img src="docs/tier1/hurdles.jpg" alt="Three bipeds race on a track with a shifted middle hurdle"></a><br><b>Hurdles of varying height and spacing</b></td>
</tr>
</table>

## Five acts, one question

| Study | What changed? |
| --- | --- |
| **I · Learning a skill** | At equal simulator exposure, PPO averaged **40.68 m** across five seeds. One pass over the same amount of experience gave **24.00 m**. Replacing the intermediate advantage horizon with one step gave **6.35 m**. Optimizer work differed. [Controls](submission/EVIDENCE.md#act-i) |
| **II · Changing physics** | Earth specialists won **1,004 of 1,440** timed contests. On a separate hard 220 m panel they finished **40/192**, against **110** with static randomization and **117** with switches. Exposure to varied physics may account for much of the benefit. Both the scoring and disturbance schedules changed. [Matched races](submission/EVIDENCE.md#act-ii) |
| **III · Finding weaknesses** | A learned rival cut Spring’s finishes from **123 to 63 of 288** compared with a fixed order. As a teacher it proved less convincing. On shifted layouts, students practising against the rival finished **171/288**, versus **189/288** with uniform practice. [Challenge and transfer](submission/EVIDENCE.md#act-iii) |
| **IV · Learning without forgetting** | On difficult 48 m courses, **PPO with self-distillation finished 192/288 against 101/288 for continued PPO**. Of the 91 extra finishes, **77 came from retaining previous successes**. [Six paired continuations](submission/EVIDENCE.md#act-iv) |
| **V · Combining skills** | Mix2-C beat its starting policy in completion in all four tested conditions. Against incumbent Living, it gained **22.6 percentage points** on ordinary 48 m courses. The hard-course comparison remained inconclusive. No overall champion was established. [Selection and confirmation](submission/EVIDENCE.md#act-v) |

**What counts as improvement?** [Watch Atlas run upside down on ice](finals/stadium/video/loophole.mp4). Rescoring that motion under an upright rule reduced credit from 62.37 m to 0.38 m. Training for upright credit improved the eight-seed mean by just 1.27 m. The same distinction matters in Act IV. With longer training on the ordinary 48 m test, guidance preserved 26 more successes but yielded 25 fewer new ones, a net gain of **one**.

## Reproduce the results

```bash
git clone https://github.com/waseem-m/the-impossible-olympics.git
cd the-impossible-olympics
python3 submission/check_results.py
```

This offline check uses only the Python standard library. It verifies checksums, reconstructs point estimates from committed records and checks the published values. It runs no training. For the full checks and simulation, use Linux x86-64 with Python 3.12, the SDL2 runtime and a CPU.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c submission/constraints-cpu.txt torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -c submission/constraints-cpu.txt -r extras/requirements.txt
./submission/run verify      # Tests, original bootstrap intervals, policy interfaces and four events
./submission/run train       # Two rounds from scratch, checkpoint reload and ten races
```

Use `./submission/run train --full` for the original five-seed PPO comparison and `./submission/run race` for matched exhibitions. [Setup, commands and limitations](submission/README.md) · [Agent implementation](finals/learning.py) · [Living self-distillation](submission/README.md#how-living-learns-from-its-frozen-parent)

## Navigate the repository

- **Current evidence.** [V4.1 data and reproduction map](submission/EVIDENCE.md) · [Corrected race results](docs/rl-study/corrected-replication/README.md) · [Correction protocol](extras/correction/README.md)
- **Historical editions.** [Tier 1 classroom show](docs/tier1/START_HERE.html) · [Earlier research index](docs/rl-study/index.md) · [Olympic Academy curriculum](extras/academy/README.md) · [Frozen-athlete audit](docs/athlete-audit/README.md) · [Archive](docs/ARCHIVE.md) · [Roadmap](ROADMAP.md). These retain earlier scores and rules. **V4.1 is authoritative for this submission.**
- **Project history and attribution.** [Contributing](AGENTS.md) · [Original credits](finals/CREDITS.md) · [Extension credits](extras/CREDITS.md) · [Local PPO modification](extras/vendor/README.md)
