# A separate standard Walker2d-v5 transfer check

The selected exhibition athlete was optimized for a 20 s task and has a remaining-time input. The first 1,000 steps of a development rollout already provide a useful score proxy. Add a genuinely separate Gymnasium check for comparison to public evaluations. Plan before calculating the final validation and test.

Only after freezing the walker choice on development data and completing the 100-key test, evaluate the selected checkpoint as is in unmodified Gymnasium Walker2d-v5. Use fresh keys 89301 through 89330 for both evaluations. The standard environment manages the horizon, fall detection, control penalty and rewards. No optimization, checkpoint selection, retuning or changed rewards. Compare two ways to represent time, keeping all other preprocessing as trained. The primary input maps the full 1,000 decisions to remaining fraction 1 to 0. The secondary input is the first 1,000 of a 2,500-decision clock. The public task is shorter. If the actor uses persistent step inputs, use its original memory updates computed from the actual observed kinematics and load sensor. Report score, survival through 1,000, distance and range. Verify the supplied rewards independently at every action.

These are correlated tests of one development-selected policy. Published results often average fixed-budget training seeds or use different evaluation and tuning conventions. No leaderboard claim, substitution for the 20 s test or comparison of sample efficiency follows.

