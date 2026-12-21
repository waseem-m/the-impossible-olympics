# The second clock

**Exploratory extension, 21 December 2026.** This question arose during a classroom rehearsal, after primary training and before collecting the comparisons below. All seven coaches, preassigned films, selection rules and the original tests in the [study plan](PROTOCOL.md) remain unchanged. No extra training.

## What prompted the test?

Both seven-bar challenge cards in Live Arena produced no legal winner across the 16 training seeds at the **same** exhibition reset 45330110. See the [rehearsal](evidence/rehearse-public.json). A different number of hurdles, a different reset process, time input, termination rule and new scoring task complicate the diagnosis. Repeating one graduate across two fields does not provide an independent second result.

One difference is especially easy to overlook. The actor receives the fraction of the episode remaining. At six seconds in a 12-second exam this value is 0.50. In a 20-second event it is 0.70. An identical body and identical course can therefore lead to different actions.

## Isolate the observation

* Use the 112 frozen graduates, including all seven schedules and 16 training seeds. Use 24 fresh development starts, keys 334002–334025. Each of the six height orders occurs four times. Keep all failures. Charge the extra simulations separately.
* Run the normal 24 m race. Keep the real 12 s deadline and normal physics, layouts, obstacle sensors, control period, initial body state, clip and judge in **both** lanes. Change only observation 17, zero-based, in the second lane. Send `1 - t/2500` in place of `1 - t/1500`, with t in 8 ms decisions. Neither race gets extra time.
* Verify equality of all initial observations and actions, the four resulting physics poses and every component other than time at the second decision. Check each normal race against the unchanged [exam](exam.py) including the entire pose history used for scoring. Keep a trace digest for each branch.
* Count legal on both, normal only, slow clock only and neither. Compare the pass fraction, mean valid prefix, contact and fall fractions. Take slow minus normal for each matched seed. Report the 16 paired differences for each coach and a schedule average within seed. Intervals are descriptive paired 95% Student intervals. No effect selects a checkpoint or changes the four primary comparisons. A low legal rate can mask motion differences. Include the fraction with a changed prefix and the first action divergence.
* Use the existing classroom student 3301, graduation, reset 333001 and the Academy coach as the default live illustration. Permit a fresh random development start, a different coach or a different seed in class. Keep classroom choices out of all tables.

## Interpretation

The initial observation is identical. With the same first action and initial state, the second decision isolates an immediate response to the clock. From then on, changed contacts, velocity, state and inputs form part of the response. This can identify an effect of the altered time cue **on the 24 m task**. It cannot establish how the actor represents time, whether a longer event is inherently harder or why every seven-bar exhibition ended in a fall. A true 20 s race gives both a different input and a different objective.
