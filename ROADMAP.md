# Project roadmap

> Historical planning record. The dates, planned work and evidence cutoffs below refer to their respective studies. For the final submission see the [course report](docs/reports/Impossible_Olympics_Report_20p.pdf), [corrected race results](docs/rl-study/corrected-replication/README.md) and [reproduction guide](submission/README.md).

**Tier 1 is complete.** Running under changing physics and hurdles of varying height and spacing are the project’s two main research directions. The evidence cutoff was 23 December 2026 at 03:04 UTC. [Project overview](README.md) · [Research report](docs/rl-study/README.md)

## Completed

| Milestone | Outcome and evidence |
| --- | --- |
| **Running robustness** | Compared Earth-only, fixed-law and switching practice in matched Cat and Biped cohorts. Published the nine-event tests, exposure and recovery analyses, and the eligible Cat timing-rival study. [Results](docs/rl-study/running-test.md) |
| **Hurdle robustness** | Tested legal completion under height and spacing changes and compared practice with ordinary, random and learned courses. [Results](docs/rl-study/hurdle-test.md) |
| **Curriculum and retention** | Completed the Academy and Memory Coach studies, including Direct and Progressive PPO controls and the standardized hurdle benchmark. [Common exam](docs/rl-study/common.md) · [Learning curves](docs/rl-study/curves.md) |
| **Recovery and alternative decisions** | Tested earlier-self teaching, continued PPO, copying and rollback. The Biped longer-rewind feasibility study stopped at its registered threshold. The earlier timing-rival counterfactual study remains available. [Recovery](docs/rl-study/recovery.md) · [Alternative decisions](extras/choices/RESULTS.md) |
| **Classroom and course release** | Delivered the offline show, interactive study guide, live Arena, course paper, comprehensive report, and reproduction instructions. [Classroom guide](docs/tier1/README.md) · [Course package](extras/tier1/COURSE.md) |

The Biped timing rival and associated motor refinement were gated because no policy qualified. The Cat rewind was conditional on the Biped feasibility result and was withheld. These are closed Tier 1 decisions. [Evidence register and gates](docs/rl-study/versions.md)

## Tier 1 follow-up studies

The frozen-athlete audit and matched extensions are separate development studies after the Tier 1 cutoff. The original stopping decisions and held-out evidence remain in the Tier 1 archive. Use the [approved continuation](docs/plans/tier1-training-improvements.md#approved-continuation-after-prs-2831) for the three extensions and frozen diagnosis, the [results and learning curves](docs/plans/extension-results.md) for the completed follow-ups, and the [reassessment](docs/plans/athlete-improvement-reassessment.md#proposed-order-and-decision-gates) for the later intervention choices.

| Question | Evidence and next decision |
| --- | --- |
| Does credit assignment change what the Biped can learn? | Finish the matched discount contrast on Earth and the full GAE curves in hurdles. Use final legal finishes, curve area, and failure modes before considering another optimizer or reward comparison. |
| Can a strong gait be improved safely? | Use the controlled Leap noise test to price and judge future home-condition speed refinement. The original action-bound study (D) and reassessment ranks 2 and 4 address overlapping stability mechanisms. Choose one controlled next intervention after reviewing the measured failure signals. |
| Can an athlete learn under changing laws without losing its gait? | Freeze Switch, Flux, and Leap as comparators. Use rank-0 same-state diagnostics before deciding between frozen-actor correction (rank 1) and exposure-matched full-policy adaptation (C2). Causal sensor history and hidden-law estimation (F and rank 5) address information access and remain separately gated. |
| Can hurdle practice improve transfer, clearance, and speed? | Use the same independent legal judge for the budget extension and frozen diagnosis. Curriculum and an optional preservation loss (E) address scheduling. Legal hurdle shaping (rank 3) addresses the objective. Isolate these choices in separate comparisons if approved. |

Judge future budgets by measured wall time, opportunity cost, matched designs, and likely scientific or athletic benefit. The [longer continuation and protected-controller results](docs/plans/athlete-refinement-session.md) report what held at longer budgets, the benefit of selecting intermediate checkpoints, and the context dependence of protected corrections. Further experiments await review.

### Engineering research proposal

The [RL engineering reassessment](docs/plans/rl-reassessment/README.md) audits experiments through PR #33 and proposes a measured next sequence. Verify controller authority and reference performance first, then consider an Earth motor-interface comparison, better hurdle approach and landing coverage, and controlled adaptation to changes in physics. The proposed work awaits independent review and a separate implementation decision.

## Presentation preparation

**31 December 2026, 09:45–09:55 Israel time.** Use the [offline theatre](docs/tier1/OPEN.html) and [speaker notes](docs/tier1/REHEARSE.html) for the talk. Keep the [live Arena](extras/tier1/COURSE.md) available for questions.

- [ ] **By 28 December:** Test the classroom projector, audio, and full-screen playback. Keep a second local copy and confirm the recorded backup plays with the network disconnected.
- [ ] **29–30 December:** Rehearse both speakers together with the audience votes and film cues. Practise the handoff at 4:35 and aim to finish at 9:30 to leave a 30-second buffer.
- [ ] **On presentation day:** Open the offline show before the slot and keep the speaker notes and backup within reach.

## Deferred

**Tier 2 remains deferred.** Additional sports, broader adversarial training, and further self-distillation studies are ideas for later consideration. The [research roadmap appendix](docs/rl-study/roadmap.md) preserves earlier proposals and their dispositions.

## History

See the [archive](docs/ARCHIVE.md) for the original milestone order, dated decision history, and demonstration releases.
