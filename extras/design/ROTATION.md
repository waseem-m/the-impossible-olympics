# What was happening at take-off?

Development trace in results/selection/landing1, 16 high starts with each of four policies. Of 72 verified jumps, 52 reached the next approach window and 20 were followed by a fall first. The 52 carried a mean 2.15 m/s forward COM speed 0.20 s after touchdown. The 20 carried 0.01 m/s. Their mean angular momenta at take-off were -1.78 and -4.82 kg m²/s around the transverse axis. Rotation of the whole body during free flight is hard to change without external contact. The biped can still move its limbs. These are exploratory associations across overlapping controllers and repeated events. Source code in tools/landing_report.py.

Try adding COM lead and velocity, height, relative torso velocity, signed and absolute angular momentum about the COM to the observation. Supply these during the whole race and as products with the active approach indicator and centred measured height. The first layers of both networks start with zero coefficients on the new features. No observation contains the results of simulating a future landing.

Pay extra near the bar proportional to forward distance, the existing precision-and-clearance factor, COM speed from zero to 3.2 m/s and a Gaussian of angular momentum with the recorded centre and width. Keep the upper cap on repeats through previously covered ground. Test a further-practice arm without the new reward and new feedback, a second seed, a different starting policy and precision arms. Use the ordinary 20 s unassisted rules for selection. Assess height response with a constant-height control. There is no prescribed timing or motor command.

The task change gives information to the learner and actively shapes behaviour. It cannot demonstrate that a preference for modest rotation would emerge from seeking race distance alone.

