# Can a graduate learn to clear three hurdles?

[Classroom race](films/Ask_the_Coach.mp4) · [Earlier Spring film](films/Three_Ages_of_Spring.mp4) · [Plan](TRANSFER.md) · [Matched results](evidence/paired/overall.csv) · [Three prespecified contrasts](evidence/paired/contrasts.csv)

**Assisted acquisition succeeded.** Every one of 12 Academy graduates improved when it could ask an independent specialist, Spring, which motor commands to use on its own states. That required 262,144 more practice decisions and expert labels per student, in addition to the expert's own career. Each student raced alone in the final tests. This is supervised transfer from another athlete. It would be misleading to count it as self-distillation or compare it directly with unaided PPO on training cost.

## Diagnose before teaching

[The physical audit](VISITORS.md) checks that specialists can compete in the Academy exam. [The budget study](BUDGET_RESULT.md) shows how Spring went from 11/144 at the Academy budget to 137/144 later, then fell back to 75/144. Strong checkpoints and longer practice can tell different stories. [The small unaided trial](UNAIDED.md) found little exposure to late hurdles. Adding sensors did not reliably solve the task. We tried [demonstrations and teacher queries](APPRENTICE.md) on two pilot students and reserved students 3305–3316 for replication.

## All 12 students, 48 fresh starts each

| Final controller | Legal finishes | Completion |
|---|---:|---:|
| Original graduate | 4/576 | 0.7% |
| Recorded demonstrations, original sensors | 330/576 | 57.3% |
| Student queries, original sensors | **427/576** | **74.1%** |
| Demonstrations with preview | 374/576 | 64.9% |
| Student queries with preview | 495/576 | 85.9% |
| Spring, single independent teacher | 43/48 | 89.6% |

Queries with original sensors improved by **73.4 percentage points** over the original graduate (adjusted interval 60.2 to 84.0). We observed 425 rescues and two losses. The 16.8-point gain over demonstrations is less certain (−0.5 to 34.2). Adding preview to demonstrations gave 7.6 points (−9.7 to 23.6). The highest count is descriptive. Neither comparison resolves whether on-policy questions or added sensors are essential. The intervals resample both graduates and resets. All 1,152 final original-sensor replays matched using the unmodified examiner with extra columns removed.

The film shows the **preassigned** graduate 3305 and start 430000, including the disappointing attempt. Classroom prediction and replay are separate from the paired estimate.

## Did the students need the Academy first?

[Registered extension](HEAD_START.md) · [Scores by checkpoint](evidence/entry/paired/summary.csv) · [Learning area](evidence/entry/paired/area.csv) · [Head to head](evidence/entry/paired/comparisons.csv)

Keep the specialist advice, query budget and evaluation starts fixed. Compare three initializations for the student. The Academy row reuses the same scores as above. All counts below are out of 576. Average success during supervised practice is the normalized trapezoidal area under the learning curve.

| Initial student | Prior decisions | Round 0 | 4 | 8 | 16 | 32 | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| Academy | 12,582,912 | 4 | 92 | 119 | 294 | 427 | 43.6% |
| Fresh | 0 | 0 | 68 | 208 | 331 | **453** | **49.5%** |
| Direct | 12,582,912 | 55 | 127 | 134 | 278 | 429 | 44.4% |

With expert advice, **a fresh student was competitive**. Academy minus Fresh was −4.5 points (interval −18.2 to +8.3), Academy minus Direct −0.35 (−12.2 to +10.9). Academy won 235 head-to-head starts against Fresh and lost 304, with five ties and 32 double failures. Against Direct the record was 263 wins, 273 losses, three ties and 37 double failures. Intervals spanning zero leave room for useful effects in either direction. The pilot's suggestion that a fresh student might have an advantage remains unresolved. A powerful supervisor can change the value of preparation. These numbers say little about learning unaided.

## Reproduce

With the project environment, run from `extras`. The checks use the compact released evidence and do not start training.

```bash
./run -m unittest discover -s clinic -t . -p 'test_*.py'
./run -m clinic.replicate paired
./run -m clinic.entry_scores paired
./live/run -m clinic.lesson ../clinic/films --verify
```

See [the source boundary](../../METHODOLOGY.md), [supervision procedure](APPROACH.md), [query and simulation ledger](evidence/paired/ledger.csv), [paired attempts](evidence/paired/starts.csv.gz) and [initialization comparison](evidence/entry/paired/comparisons.csv).
