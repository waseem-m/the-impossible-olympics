# Is all that preparation necessary?

**Two-student pilot.** The most surprising finisher in the supervised classroom was the student that had **never run**. Both fresh policies went from falling on every start to 22/24 legal races after asking Spring. This result concerns transfer from a specialist and motivates checking the same question in a larger group. It leaves the ordinary PPO and self-teaching studies intact.

| Starting mean | Prior actions | Round 0 | 4 | 8 | 16 | 32 | Average over practice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh | 0 | 0 | 10 | 20 | 36 | **44** | 61.5% |
| Academy | 12,582,912 | 0 | 9 | 10 | 26 | 41 | 47.9% |
| Direct | 12,582,912 | 0 | 19 | 4 | 35 | 33 | 51.0% |

Legal completions out of 48 at each stage, from two training seeds and 24 paired physical starts per student. Each round contains 8,192 new student-environment decisions and the same number of specialist labels. The last column is the normalized trapezoidal area with the actual, unequal round spacing. At all tests the original 64 inputs drive the student without Spring. All students have the benefit of the teacher's earlier development and success. [Training costs](evidence/entry/adviser/ledger.csv) · [Student results](evidence/entry/adviser/students.csv) · [Stage scores](evidence/entry/adviser/summary.csv)

### Why race wins and pass counts disagree

Direct finished eight fewer times than Academy but beat it **30–17** with one shared failure. Among 27 races with two legal finishes, Academy took a median 52 ms longer. Each learner's pass rate by itself misses what happened in those close races. On each seed the Academy start yielded fewer passes than Fresh and more than Direct. The descriptive 97.5% crossed intervals for the differences in passes cover zero in both cases. [Exact pairings and intervals](evidence/entry/adviser/comparisons.csv)

These results cannot distinguish an unlucky training run from harm or benefit from prior training. A separate, [previously specified test](HEAD_START.md) compares 12 historical initializations on 48 new physical starts each. All 480 new pilot exams and 240 previously graded Academy exams enter the check. The latter are linked once to avoid counting them as new data. Run `./run -m clinic.entry_scores adviser` from `extras` to verify.
