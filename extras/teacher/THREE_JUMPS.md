# Three jumps, two versions of one athlete

**Acquisition diagnostic · 22 December 2026.** The [registered search](NEXT_BAR.md) found examples. Neither career met the threshold to train a new student. End that search here. [Exact trial log](evidence/next-bar/runs.csv.gz) · [Counts by reset](evidence/next-bar/summary.csv)

## A finish that no one checkpoint produced

On the Academy career, nine checkpoints tried the same 24 practice starts. None of their 216 attempts finished legally. At the first sensor cue for each new hurdle, branching to an older or newer version after an already-verifiable clearance created five legal runs. These came from **two starts**, both with the bars in descending order (32, 22 and 12 cm). On another ten runs the athlete cleared all three but fell before the finish or timed out. Nine of the 24 starts produced a path with at least two jumps, up from five before search. For the Refreshers career, just five starts offered a valid first jump and no path had two. Both careers come from a single PPO seed, 3302.

The random control matched the number of assigned scripts per reset. It found no legal races. Counts of realized paths and decisions differ because an earlier fall makes later choices irrelevant.

| Career | Added searches | Unique pose traces | Motor decisions | Legal attempts | Different winning starts |
|---|---:|---:|---:|---:|---:|
| Academy, use a certified jump | 768 | 768 | 665,082 | 5 | 2 |
| Academy, random | 768 | 463 | 513,628 | 0 | 0 |
| Refreshers, use a certified jump | 48 | 48 | 46,317 | 0 | 0 |
| Refreshers, random | 48 | 39 | 33,953 | 0 | 0 |

The archived races added 131,345 and 117,259 replayed decisions respectively. Search could spend longer on viable paths. A script-count comparison alone cannot establish equal computation. The earlier demonstrations were scarce and the search still covers fewer than six winning starts in either career. **No fitting, promotion or extra search.**

## Is the recovery specific to one layout or one pose?

Take the fastest new legal example, **105000005**, for an explicitly selected film. The same body ran under its unit 104 policy for the opening, unit 128 on seeing hurdle two, then unit 104 on seeing hurdle three. This is a relay of one student's skills. Unit 104 alone hit a bar. Unit 128 alone fell. Staying with 128 after the first exchange also ended in a fall. Returning to 104 yielded **8.544 s**. The smallest sampled margin was only 0.222 mm. Native geometry and the interpolation check both passed. This tight example gives no safety guarantee on different poses.

Run the following **fixed diagnostic** on development starts 439008–439031. No learning, rewinds to search for better alternatives, selecting on scores or access to final evaluation data. Both searches are closed. Ask how often this particular relay and its component behaviours work when the runner has different initial velocities or the course order is changed. A test over all six orders is important because the two successful starts confound height order with initial pose.

* Keep each initial position and velocity vector fixed while testing all six permutations, giving **24 independent resets**, 144 pose-order combinations. Generate ordinary physical layouts using the original environment. Restore the new start using the original state generator and a full MuJoCo reset. Check the standard order assigned to each key against the unmodified simulator. Compare matching prefixes through the first observed difference in ordered heights.
* Fix the opening to unit 104. Cross unit 104 and 128 at each of the next two cues as a two-by-two ablation, plus unit 128 throughout. Every choice follows the script, regardless of whether preceding jumps count. No access to results or hidden physical state at deployment. All five scripts on every course, **720 races**, plus 120 ordinary-order validation replays and the five original selected traces. Use the actual observation bit that indicates a bar is visible. Verify precise continuity of actions and poses before the two possible changes and the original native clearance rules. No actor gets a reset at a handoff.
* Report all outcomes, order-specific rates, first two and all three legal jumps, failures after the final jump, legal finishes and cost. For the selected relay show paired outcomes against keeping 104 and against staying with 128 after the first switch. Show the distribution across individual poses. We are testing the fragility of one example after inspecting an archive. No population inference, search for a champion or update to the original advancement rule follows.
