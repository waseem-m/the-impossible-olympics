# Can an athlete coach itself?

**Fifteen minutes, including three votes.** Open the [short cut](README.md) before class. Press 1, 2 or 3 for the room's choice, Space to play, R to reveal and N to move on. Each example uses development data. Let one representative number and one limitation survive each section.

## 0–3 minutes · The hurdle that saves a runner

Ask whether an empty track is easier than hurdles. Take the first vote and play **The invisible hurdle**. All three lanes are physically empty. They share a controller and identical initial poses. Only the clock input and local readings change. At the ordinary clock, adding those readings changed reaching 16 m from 0/24 to 24/24. Sixteen also stayed up for the full test. A longer clock alone rescued none.

Explain the problem. MuJoCo advances a biped four times per decision. Every 8 ms a neural network sees a 64-number observation with body measurements, time remaining, command and local hurdle information. It chooses six continuous motor controls. A moving athlete earns reward for progress, posture, alternating steps, clearing obstacles and landing. Falls, collisions and effort cost reward. The judge separately checks for contact, controlled landings and a legal 24 m finish in 12 s. Maximizing shaped return can miss what spectators value.

This graduate was selected because it was surprising. Its earlier flat-running score was 24/24. Compare the selected runner with the complete paired cohort before generalizing. A local measurement can trigger a different stride even if no object is there.

## 3–6 minutes · Why PPO? What does the coach add?

Ask how many joint commands a table would need with just five levels per motor. There are already 15,625 combinations per observation. A Gaussian actor proposes continuous commands, using sampled actions during practice and the clipped mean for the exam. The critic helps estimate whether the consequences were better than expected. PPO clips the incentive to keep changing a sampled action's probability once it has already moved far enough in the helpful direction. It can reuse a rollout over several optimization passes. This limits one source of instability, without guaranteeing either a small policy change or immunity to forgetting. New rollouts cost simulator time.

The original Academy lost balance severely in 13 of 16 sequential students. What if the old student gave advice? Memory Coach saves 8,192 balance observations. The later actor pays for moving its motor means away from its old answers on those observations. Old returns never enter the new PPO rollouts. Contrast plain training, matching a recent policy and physical refresher lessons. Direct and progressive hurdle training address a different question about spending the whole budget. Everyone in the main comparison gets 12,582,912 decisions. Give the class the paired balance and legal-finish differences. The number of independent training seeds is 16.

## 6–10 minutes · Can a former champion teach its future self?

Take the second vote and play **The comeback**. Later Spring finishes more races on the harder course and fewer on the original. To test recovery, fork the same struggling athlete. Give each student 32,768 additional actions. Copy asks the earlier policy for a response on the **current student's** states. Proximal policy distillation adds reward learning and adjusts how strongly the student follows its teacher.

Across the same two courses and eight practice seeds, Copy finished 659 of 768 chances against 484 for continued PPO, a gain of 22.8 points. All eight seeds gained. The proximal version finished 661. An ordinary KL penalty finished 677, the best observed count. These numbers support asking an earlier self for help. They give little reason to prefer the more elaborate weighting. All students descend from one Spring. Equal decisions do not equalize the cost of teacher inference.

Contrast that with new skill acquisition. A specialist answering another student's questions is external supervision. A second output for standing preserves running by design. Neither result by itself demonstrates that an athlete can teach itself a skill it never possessed.

## 10–14 minutes · Coach the opponent

Invite a volunteer to choose when to announce the motor fault in Timing challenge. Limit the choice to 30 seconds. Use **The rival rewinds** even if the live setup is unavailable. A runner gets two seconds' warning, then reduced drive for seven seconds. The rival chooses between calling now and waiting. During practice, reset the simulator and try every timing. For each visited state ask whether announcing now leaves the runner less distance than waiting under the current policy. Shift the probability toward the better choice. The deployed student gets no future outcomes.

Across 12 parent policies and 1,024 fresh resets against Relay, the deterministic feedback rival cost the runner an extra 1.39 m over its parent, 0.65 m over more PPO and 1.01 m over a direct alternative using the same outcome information. The extra practice information had a cost. **Sampling reversed the result.** A policy can make better decisions at its most probable action while its entire distribution gets worse. A tuned simple timer was also strong against the other runner.

## 14–15 minutes · Close

Open **Final reveal**. On the start selected in advance, teaching Switch made the rival look worse. Ask the room whether to keep it. Press **2**. Across 12 parent seeds and 192 resets against each opponent, the student with memory cut 14.36 m from Switch and allowed Relay just 0.10 m more. Teaching only Switch let Relay gain 12.34 m. Mixed practice remained competitive when earlier scores were available. Both runners were now known. The old rival could teach what to keep. Rewinding the simulator showed it what to change.

**Evidence for questions.** [Observation study](https://github.com/waseem-m/the-impossible-olympics/blob/stride-cues/extras/cues/CASE.md) · [Memory and compute](https://github.com/waseem-m/the-impossible-olympics/blob/memory-coach/extras/memory/PROTOCOL.md) · [Spring](https://github.com/waseem-m/the-impossible-olympics/blob/athlete-teacher/extras/teacher/REMATCH_RESULT.md) · [Rival](https://github.com/waseem-m/the-impossible-olympics/blob/alternative-decisions/extras/choices/RESULTS.md) · [Sources and research extensions](https://github.com/waseem-m/the-impossible-olympics/blob/athlete-teacher/extras/teacher/LITERATURE.md). Distinguish course Gaussian PPO from the external distillation methods and the project's feedback adaptation. The simulator, films and paired assessments are engineering and experimental design.
