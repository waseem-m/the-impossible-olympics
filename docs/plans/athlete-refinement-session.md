# Biped refinement after Tier 1

[Integrated follow-up roadmap](../../ROADMAP.md#tier-1-follow-up-studies) · [PR #32 baseline and diagnostics](extension-results.md) · [Checkpoint and scoring registration](../../extras/refinement/protocol.json)

The four-hour session began at 17:24:36 on 23 December 2026 Israel time. The additional hour was available for fitting, evaluation and reporting. New correction fits had a 21:00 safeguard, leaving an evaluation and publication reserve before 21:24:36. The earlier fixed endpoints remained mandatory where feasible. The CPU runs used independent single-threaded workers and staggered optional work. The locked Tier 1 banks were outside this follow-up.

## Registered comparisons

- **Hurdle GAE.** Extend the six Wide/WideShort continuations from 1,536 to 3,072 updates, with the original PPO settings and constant terminal .000009 learning rate after 1,536. Restore six optimizer, simulator and RNG packets at 1,152 and check the resulting PPO updates and policy tensors against the archived trajectory through 1,280. Verify the checksum-bound 1,536 recovery packets before continuing using the tested recovery path. Keep the 2 ms legal-clearance judge, four physical course panels and training lineage. The three paired continuation seeds share one original specialist ancestor. The fixed stopped checkpoint has a different question from a validation-selected deployable checkpoint.
- **Earth discount.** Extend the two paired original seeds in both the .990 and .998 arms to 9M. Both used λ=.95. Replay the 2.25M–3M interval exactly. Use the Tier 1 Biped schedule, .0001 to 3M and a linear decline to .00001 at 9M. The full race remains 20 seconds, and distance includes failures.
- **Native-noise Leap.** Extend both seeds from 900k to 3M with the same .00006 rate, native observation interface, and trainable exploration standard deviations carried in Adam. Validate the 675k–900k interval exactly. Retain frozen Leap for stability and the original faster specialists for absolute performance. The earlier high-noise controls provide historical context at 900k only.
- **Checkpoint discovery.** Use one common seven-age grid per study, with equal opportunities for each arm and seed. Select for legal finishes first. Break ties by overall distance on Earth, or by faster legal finishes on hurdles, then by earliest age. Register checkpoint digests before scoring the independent panel. Evaluate both the selected candidate and the mandatory last common point. Use the PR #32 development keys only to extend the existing learning curves on the same panel.
- **Earth correction.** Start from the frozen 25.43M-decision running specialist. Use a zero-mean Gaussian PPO correction with a 20% directional-headroom limit. Compare the existing speed/health/effort objective with a matched optimizer and controller that replaces the effort term with positive actuator work and tangential slip under load. Calibrate each term to half the old frozen-parent command cost, measured from eight reserved trajectories. Integrate work and loaded slip at the 2 ms physics cadence. Both arms pay the same simulation instrumentation cost. Match three fresh paired seeds and compare mandatory endpoints. The primary result is speed and completion on 96 independent starts, with mechanical cost on joint finishers. The advancement screen requires a 3% distance gain over the fastest frozen reference, 95% finishes within 3 points of Leap, a distance benefit over the trained control on two of three seeds, and at most 10% more work per metre on matched joint finishers.
- **Switch correction.** Start from frozen Switch. The ungated and gated small Gaussian controllers have the same inputs, weights, resets, reward and scheduled exposure. The gate opens on the observed law change and closes two seconds after restoration. Earth training still occupies two of six lanes, alongside two Moon and two Ice lanes for each planned window. The weakest-leg law is an untrained transfer condition. Two-law Medleys test unseen combinations of the trained interventions. A frozen Earth trace must match bit-for-bit when gated. Use the original progress, survival and Earth-preservation screen. The weaker-leg and Medley endpoints are reported per law and cannot be hidden inside a pooled gain.

Work in `extras/refinement/` reused the project's existing PPO, Gaussian observation adapters, physics, and independent judges. Protected actors only supply continuous nominal motor commands. The experiment keeps the historical reset, clock and score definitions, with no physical coupling between racing lanes.

## Reproduction

Run the reproduction command from the project root with the project Python environment. Provide a new destination.

```bash
export OLYMPICS_PYTHON=/path/to/olympics/environment/bin/python
./extras/run -m refinement.publication /absolute/path/to/athlete-refinement/extras/results/artifacts /absolute/path/to/new/evidence
```

Completed study directories begin with `three-hour-` even though this session was extended to four hours. Use the archived training, selection and scoring registrations for exact per-job revisions, seeds, paths, practice and timing. MuJoCo recovery files contain serialized Python objects and should be loaded only from the trusted local archive.
