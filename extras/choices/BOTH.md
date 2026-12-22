# One rival, two opponents

**Plan frozen 22 December, after the [practice screen](SECOND.md), before any new races.** See [the recorded choice](evidence/second/decision.csv). Both signals qualified with the middle memory penalty. Commit the protocol and fit all policies before generating the field. Do not select again.

## The question

Can a rival learn to attack Switch by studying alternatives while preserving the original danger it poses to Relay? Distinguish a new skill, retention of an old one, and overall performance. A runner covers fewer metres when the rival does well.

* Use all twelve original state PPO parents, 7101–7112. Follow the [exact same practice and optimizer](SECOND.md) in three groups of four. Verify the first group's weights and decisions against the saved screen. Publish all fits and all checkpoints. Give no runner ID, start ID or extra live information to any single network. No new physical training data. Account separately for the parents, the cached simulations and the student fits.
* Evaluate the parent, new-only, all three memory strengths and mixed practice, separately for each signal. Two explicit privileged controls know the athlete identity and use either its fixed school clock or two networks (parent for Relay, new-only for Switch). Also report the best decision per start with advance knowledge as an unattainable reference. Same runners, observation times, 2 s warning, slowdown and 20 s horizon as in the [first timing study](https://github.com/waseem-m/the-impossible-olympics/blob/timing-rival/extras/rival/PROTOCOL.md).
* Use new development starts 387500–387691 inclusive, paired across runners. Recompute every announcement from reset, 192 × 2 × 21 = 8,064 races. Count early falls, including before the decision. Record distances, announcement indices, deadlines, integrated stochastic results and legal recovery intervals. For all twelve seeds, also replay the parent and the new-only, memory 3 and mixed students for each signal on the first eight starts of both runners. Compare uninterrupted decisions and trajectories with the grid, 1,344 extra simulations. No re-tuning, no access to the championship bank.
* Fix the film, if made, to seed 7105 and the first key. A later juxtaposition of contrasting cases must identify the selection rule and the full score.

## Decisions fixed before the exam

For the **reach-weighted** signal with memory 3, use deterministic announcement, equal weight per seed, key and (where relevant) runner. Use three paired contrasts, positive when favourable.

1. Acquisition measures metres saved against Switch relative to the parent. Require evidence of a gain greater than 6 m.
2. Retention measures metres saved against Relay relative to the parent. Require a loss smaller than 2 m. A small point estimate alone does not establish this.
3. Consolidation measures metres saved averaged over both opponents relative to the new-only student with the same update rule. Require an advantage greater than 1 m.

These are the practical margins used at screening. Use 24,000 crossed bootstrap draws (seed 387222), resampling PPO seeds and start keys independently and keeping each paired draw together across runners and arms. Compare each lower one-sided percentile bound at 0.05/3 to its margin. Report all three bounds and a joint positive result only if all pass. The 12 parents share the training table. Interpret uncertainty conditionally, with eight parents outside the pilot also shown separately. No claims about other opponents, practice samples or interventions.

Report the exact-gradient counterpart and memory versus mixed practice as secondary, with ordinary two-sided 95% intervals. Show the difference of the two memory effects as descriptive. Never infer that memory is needed if mixed practice explains the result equally well. A two-runner result tests consolidation on known opponents. Transfer to an unseen competitor is a different question.

The original single-runner study and counterfactual comparison retain their own locked hypotheses and data. This extension deliberately trains on Switch. The loss using a previous policy and counterfactual feedback is an external, course-connected research extension.
