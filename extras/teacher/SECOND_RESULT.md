# Sometimes the teacher has no better answer

Spring 960 kept clipping the last hurdle. Could we pause a practice race and try a different command? We let the same runner try **25 responses** at the same point in each of its 24 practice races. A teacher with perfect hindsight could rescue just **two**. We stopped before training a student on those labels.

[Rule set before replay](SECOND_CHANCE.md) · [First impacts](PAST_RESULT.md) · [Every option](evidence/second-chance/fixed.csv) · [Hindsight ceilings](evidence/second-chance/ceiling.csv) · [600 decisions and outcomes](evidence/second-chance/trials.csv)

| Existing practice races | No change | Best fixed¹ | Best per start² |
|---|---:|---:|---:|
| Standard | 4/12 | 6/12 | 6/12 |
| Shifted | 4/12 | 4/12 | 4/12 |
| Both | 8/24 | **10/24** | **10/24** |
| Subset ending at 32 or 35 cm | 0/8 | 0/8 | 0/8 |

¹ Negative adjustment to motor 4 (left knee, counting from zero) for 15 motor commands from 1.8 m away. Each action still uses the actual current state and the usual motor limits. The choice came from these same starts.

² The best outcome chosen *after* observing what happened in every branch. This is an upper bound on legal finishes for this menu alone. With only right-leg choices plus the original, hindsight reached 10/24. With only left-leg choices it also reached 10/24. Both rescues, starts 120000005 and 120000011, were on the **same height order** with a 12 cm last hurdle. No new layout or independent athlete was tested.

## What limited improvement?

Three starts never presented the third choice. They remain failures for every method. On the other 21 starts, 485 of 504 alternatives changed at least one actual command. The other corrections could be absorbed by clipping, or never come due. The unfitted baseline and both easy rescues account for the full clearance ceiling. A more accurate classifier of these alternatives could not have solved the high bar.

The finding rules out this particular late correction as a productive teaching signal on these examples. It does not rule out earlier preparation, coordinated movements or a larger repertoire. The [original specialist history](https://github.com/waseem-m/the-impossible-olympics/blob/hurdle-clinic/extras/clinic/BUDGET_RESULT.md) shows that the body can solve the course. No practice or test keys reserved for an adaptive student were used.

## Replaying one second chance

For the full screen we copied the solver, its warm start, sensor counters and contact history. Shared prefixes and suffixes took 98,791 motor decisions. Independent full runs for all 25 choices on the first reset on both courses added 40,551. Every command sequence, 2 ms position and verdict matched. The unchanged path also reproduced the original commands and trajectory on each of the 24 starts. The [receipt](evidence/second-chance/receipt.json) records 103.3 worker CPU seconds and 247.1 elapsed seconds under concurrent load. The initial two-start engineering check separately repeated 46,974 commands.

Use the [same clinic dependency as the previous experiment](PAST_RESULT.md) and run from `extras`.

```sh
./run -m unittest teacher.test_chance
./run -m teacher.chance_screen
./run -m teacher.chance_screen --run results/teacher/another-screen --workers 2
```
