# Is the rival picking the moment or reading the runner?

**Secondary explanation fixed on 22 December 2026, before scoring the main challenge.** [Original test](PROTOCOL.md) · [Practice reconstruction](AUDIT.md). Keep the original attacks, evaluation, inference and criterion for success. We already know practice and selected classroom outcomes. This note adds no training, strategy selection or significance tests. The calculations use the existing development replays.

## Why check the shuffle?

Suppose a clock always waits until seven seconds. A runner that falls at six seconds receives the default of nine seconds in the policy records. Shuffling those two assignments across starts can move a genuine seven-second attack to nine, even though a clock cannot read a runner. Our original reassignment is still a fair measure of the delivered assignments. We also want a comparison that cannot credit a controller for a runner that has already stopped.

1. **Quantify both contributions.** Measure in metres, positive for an attack that reduces displacement. Let D be the observed mean runner distance under the learned strategy, F under the clock tuned on separate practice resets and R under exact reassignment. Report F − D = (R − D) − (R − F). The first term is the gain from pairing times with starts. The second is the cost of that overall mix of times versus the fixed clock. Either may be negative.
2. **Use a clock matched among runners still eligible.** At each possible decision, average the attack probability over starts still running and still waiting under the learned policy. Call this number h. Run a fresh clock that has the same h at that instant for every runner. It cannot observe physical information. If nobody remains in the original risk set, define h = 0 before the forced end. This descriptive baseline uses the decisions on these starts, including which runners remain, but never optimizes using the scores. The standalone clock need not recreate the same risk set. Record the count of uncovered times and repeat with h = 1 at these times as a sensitivity check.
3. **Locate the gain.** Take a clock-only continuation. For each time in order, replace one more clock decision with the rival's decision. All earlier decisions already use the rival and future decisions still use the clock. The total improvement is the sum of the reductions in expected runner distance at these replacements. Report every time in seconds and the distance contributed. No handpicked time becomes a training feature.
4. **Repeat with sampling.** The tournament announces at the first strictly positive logit difference or the deadline. Also use the original softmax probability of announcing at each observed state to integrate expected performance over all 21 possible times exactly. Mask decisions after a fall. The stochastic and deterministic controllers share weights, but need not behave alike. Report the difference in effective warnings and terminal return between them. Do this on Relay and Switch for each of the 12 selected policies of both modes. Keep all results. Show the limits of the clock-only control.

## Calculation

For start i, let xᵢⱼ be its terminal distance when announcing at index j. The fallback is the last index. Let pᵢⱼ be the rival probability, aᵢⱼ indicate that the runner can hear that announcement, and wᵢⱼ be the probability of waiting to j from the start. Then the chance mass that can act is rᵢⱼ = wᵢⱼ aᵢⱼ. For eligible decisions use hⱼ = Σᵢ rᵢⱼ pᵢⱼ / Σᵢ rᵢⱼ. Let vᵢ,ⱼ₊₁ be that start's expected terminal distance under the clock from the next step. Compute v by going backwards from the final column. The reduction from replacement at j is the mean over starts of

```text
rᵢⱼ × (pᵢⱼ − hⱼ) × (vᵢ,ⱼ₊₁ − xᵢⱼ).
```

This follows by weighting each of two possible outcomes by its probability. The mean sums exactly to clock minus learned distance across decision times. Check with independent full distributions on small problems. When the clock's benefit of announcing now over waiting is identical across all active starts, matching contributes zero at that time. A state-blind clock must show zero matching benefit even with early falls. For a fully uncensored population the clock distribution equals the original histogram and the two matching gains agree.

This is accounting for a given replacement order, a finite grid and two runners. Other orders can assign credit differently. It cannot identify the effect of an individual sensor or prove that a rival understands gait. Treat each training seed as a paired unit. This is mathematical analysis and a physical control comparison. The course PPO learner, reward and policy selection stay fixed.
