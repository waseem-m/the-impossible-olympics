# Robust reinforcement learning in two sports

> **Historical classroom edition.** The presentation and its paper preserve the original Tier 1 results. For submission use the [V4.1 course report](../reports/Impossible_Olympics_Report_20p.pdf) and [current evidence](../../submission/EVIDENCE.md). The packaging steps below belong to the earlier release.

**The Impossible Olympics** · University of Haifa · 31 December 2026 · 09:45–09:55 Israel time

Open the [classroom home page](START_HERE.html) from the local checkout in a browser with H.264 support. Internet access is unnecessary. The two research questions carry equal weight. In running, change gravity, traction or power during a race. In hurdles, change obstacle heights and gaps on otherwise ordinary Earth. The same PPO ideas can produce very different kinds of failure.

| What to open | What to do |
|---|---|
| [Study guide](STUDY.html) | Toggle the duration of a motor fault. Then try changing height and spacing separately. The panels recalculate descriptions of measured outcomes. |
| [Presenter copy](REHEARSE.html) | Print it or keep it on a separate device. Waseem opens, Doaa takes over at 4:35. Allow 30 seconds before the end of the slot. |
| [Offline theatre](OPEN.html) | Use F for full screen and Space for the next cue. Collect three votes, then show the examples and matched results. Right arrow skips a film. Notes are visible to everyone on that display. |
| [Live Arena](../../extras/tier1/COURSE.md) | Run `./extras/tier1/play` from the repository root. This separate application computes actions and physics live. Use it for a new race or questions after the timed talk. |
| [Historical Tier 1 paper](Report.pdf) | A short, independently readable report and references. |
| [Historical research report](../rl-study/The_Impossible_Olympics_v1.2.pdf) | Teaching text, lineage, results, changed conclusions, evidence ledger and earlier snapshots. |

## What changed

* The Earth-only Cat group travelled furthest over five changing races. The one-law-per-episode group led when the weak motor lasted all 20 seconds. The Biped results chiefly expose early falls. No Biped qualified for the timing opponent.
* One middle-bar shift cost Spring 23 net finishes out of 96. Vault kept 62 finishes after the height change, yet 46 individual verdicts flipped. Both results concern particular trained athletes.
* Earlier-self advice recovered a lost Cat gait. Copying and reusing the original policy were competitive. Neither the clock opponent nor the two course designers passed the full test of adaptation. Hard courses alone do not establish improved training.

[First-pass reuse decisions](../../extras/tier1/REUSE.md) · [Running rules](../../extras/tier1/PROTOCOL.md) · [Hurdle rules](../../extras/tier1/HURDLES.md) · [Final eligibility](../../extras/tier1/evidence/tables/parents.csv) · [Costs](../../extras/tier1/evidence/accounting/bill.json) · [Matched estimates](../../extras/tier1/evidence/tables/comparisons.csv)

## Check or rebuild the presentation

Start from the repository root with the [course setup](../../extras/tier1/COURSE.md). This workflow reads existing evidence. It uses no training data from protected tests. The offline statistics use the five released score packets. Film generation needs the normal live dependencies and FFmpeg. Figure rebuilding also needs Matplotlib. Publication PDFs have a separate toolchain.

```sh
out=$(mktemp -d)
python3 docs/rl-study/check_standard.py
python3 docs/tier1/check_text.py
./extras/run -m tier1.rehearse --check
cp docs/tier1/STUDY.html "$out/guide.html"
./extras/run -m tier1.lab "$out/guide.html"
cmp docs/tier1/STUDY.html "$out/guide.html"
./extras/run -m tier1.figures --out "$out/figures"
SDL_VIDEODRIVER=dummy SDL_RENDER_DRIVER=software ./extras/live/run -m tier1.cadence
```

The original software display checks sustained about 49.6 frames/s with a 50 Hz display target in a Cat medley with interventions, a Biped hurdle race and a Cat timing race. Every policy keeps its own control rate. The final trajectories were verified against uninterrupted simulation. These checks cannot certify a particular classroom screen or audio connection.

## Recordings

The [film rule](../../extras/tier1/EXHIBITION.md) fixes the start and practice block. There are eight new races in [the film folder](../../extras/tier1/films) and eight historical choices in the player. Checked-in copies use 720p at 50 frames/s. The production path creates 1080p masters and compares decoded samples with the actual render. Use a fresh path and choose any subset of names.

```sh
mkdir "$out/films"
./extras/live/run -m tier1.film --folder "$out/films" --codec cpu \
    cat-medley biped-medley cat-clock biped-field cat-field pick-a-bar spring-rival comeback
```

## Course package

The [short paper](paper.txt) uses Arial from a licensed local installation and ReportLab 4.4.10. The [extended book](../rl-study/PRINT.md) has its own rebuild instructions. The standalone grading archive reads tracked files from the indicated revision. It omits video, private archives, environments and teaching-only tools.

```sh
python3 docs/tier1/course.py --regular "$arial" --bold "$arial_bold" --output "$out/paper.pdf"
python3 extras/tier1/handin.py "$out/RobustRL.zip" --revision bdd4ecea9adb8d47ae020e087a6ee8620692354f --report docs/tier1/Report.pdf
unzip -q "$out/RobustRL.zip" -d "$out/inspect"
(cd "$out/inspect/RobustRL" && sha256sum --quiet -c SHA256SUMS)
```

Use the top-level README inside the archive to check the results without GitHub access. Each speaker should be able to explain observation, reward, exploration, evaluation and at least one limitation in both sports. Speaking roles are independent of authorship. Report the team's actual contributions when required.

## Copy the show to another computer

Use the same ZIP as above, a new output directory, Python 3.12 and Pandoc. The archive includes local evidence tables, versioned course and reading PDFs, the older film examples, offline exercise data, the gradeable ZIP and a SHA-256 manifest. Decompress the entire archive before opening START_HERE.html. External repository links in the reading material require access.

```sh
python3 docs/tier1/pack.py "$out/show" --grading "$out/RobustRL.zip" --archive "$out/Show.zip"
(cd "$out/show" && sha256sum --quiet -c SHA256SUMS)
```

By default the package has the repository screening copies. With access to the original eight full HD masters and their JSON receipts, add `--masters "$master_folder"`. The writer checks the master hashes against the released film receipts. The source commit of the course ZIP is fixed even when only the presentation changes. Preserve that Git revision when cloning a shallow copy.
