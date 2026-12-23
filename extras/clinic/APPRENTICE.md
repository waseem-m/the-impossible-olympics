# The teacher can leave the stadium

Two original Academy graduates started at zero legal finishes on the pilot course. With **262,144 new decisions and 262,144 expert labels each**, can an actor with its original observations finish a 24 m race over three solid obstacles? See the [teaching rule](APPROACH.md), [complete scores](evidence/adviser/summary.csv), [costs](evidence/adviser/ledger.csv) and [all pilot outcomes](evidence/adviser/starts.csv.gz).

| What the graduate sees | How it practised | 3301 | 3302 | Total legal / 48 |
|---|---|---:|---:|---:|
| Original | Frozen | 0 | 0 | 0 |
| Original | Spring drives, student watches | 14 | 14 | 28 |
| Original | Student drives, asks Spring | 21 | 20 | **41** |
| Preview and landing | Spring drives, student watches | 23 | 15 | 38 |
| Preview and landing | Student drives, asks Spring | 20 | 22 | 42 |
| Full | Spring drives, student watches | 23 | 19 | 42 |
| Full | Student drives, asks Spring | 17 | 13 | 30 |

Each parent received the **same 24 resets**. The single frozen teacher finished 21/24. Repeating this number alongside two students would double-count the teacher. Both teaching rules make 7,168 Adam updates on 1,835,008 examples drawn with replacement. During Questions, Spring drove just 20,498 and 20,541 commands. Its influence on who drives vanished in round five. It continued to label observations until the end of practice. At the race there is no instructor.

We physically removed all 413 extra inputs from the two original-sensor conditions. The untouched Academy examiner ran all **96** trajectories with just 64 inputs, a 64 × 64 tanh network and six clipped commands. Every pose digest and verdict matched. [Read the replay checks](evidence/adviser/verdicts/receipt.json). Students that queried their instructor finished 9, 10, 26 and 41 of 48 races across the four scheduled checks. At the end they averaged 2.81 consecutive legal jumps, touched a bar in seven of 48 races and fell in five races. Their legal finishes averaged 6.98 seconds.

Two distinctions matter. The original sensors supported a good policy here even though removing cues from a policy that relies on them was damaging. The full-input student got *worse* with Questions in both careers. Richer input, different state visitation and extra parameters can interact. The screen cannot identify the mechanism or rank strategies reliably. These are exploratory students from two seeds.

Spring was trained separately with a different curriculum and extensive prior selection. Count its ancestry of 13,893,632 commands and each graduate's 12,582,912 previous commands separately from the apprenticeship. This is a test of **assisted acquisition**. The value of Academy initialization and the ability to invent demonstrations are separate questions. The [registered replication](TRANSFER.md) uses 12 other students, 48 fresh starts, three paired contrasts and no further adjustments to the teachers.
