# How often did PPO explore?

The original logs retain every update's optimizer diagnostics and cumulative counts by announcement, plus the initial and final policy. They do not contain every episode's score or the identity of each queried cell. A histogram cannot reconstruct those outcomes, because the rival chooses its time based on the individual athlete.

**Supplementary decision, before inspecting the challenge.** Replay the same 48 training jobs to reconstruct the learning curves and the exact amount of outcome information the rival used. Keep the original choice of learning rate, endpoint and tests frozen. No new policies from this audit will enter a race or replace an actor.

* Recreate PPO from the archived settings with the same environment RNGs. Track the number of distinct (start, announcement) entries returned through the original terminal reward. Count repeated queries and censored starts. No new MuJoCo simulations. Only the chosen outcome is used at each termination.
* Without drawing random numbers, inspect the practice table at the 0th and every fifth PPO update. Record both deterministic play and the exact expected distance under the two-action policy. For a start that falls while the rival waits, assign surviving probability mass to the recorded deadline outcome. Also record the entropy of the distribution over the 21 possible assignments. It differs from the per-decision training entropy.
* Require exact agreement with every archived non-time training field after every update and bit-identical initial and final policy tensors. Treat the curves as unavailable whenever the original path fails to reproduce. Report overhead separately. The new observations are retrospective. No repeated selection or early stopping.
* A shrinking entropy or broad coverage diagnoses behaviour. Neither establishes an optimal exploration bonus. The stochastic objective and first positive logit rule used for the tournament can disagree.
