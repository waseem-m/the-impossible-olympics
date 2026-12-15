# A higher body or a different posture?

A higher foot in a replay can come from a higher whole body, a change in how far the lowest part extends below the body centre, or both. The torso alone is a poor proxy. Use the actual masses and the centre of each rigid link from the MuJoCo body definitions. At the **exact physics tick** of maximum whole-body floor gap in the existing ±1 metre first-approach window, compute the centre of mass in the vertical direction, Z. Use the earlier tick for ties, even when the maximum is below the nominal floor. Check the mass-weighted mean of link centres against the simulator's subtree centre. Use the original solid geometry in all races and retain every current jump verdict.

At the chosen tick let g be the signed distance from the lowest point of any simulated capsule to the floor. The reported gap G is max(g,0). Define reach R = Z − g and floor correction F = max(−g,0). R is a vertical difference in metres. The following accounting holds for every pair where both windows were reached.

**G40 − G12 = (Z40 − Z12) + (R12 − R40) + (F40 − F12)**

Positive reach contribution means the lowest point is closer to the centre vertically. Tilt, retraction and a change of the lowest link can all contribute. The times of the two peaks can differ. This measures a centre shift at peak gap and a change of shape there. It cannot isolate causes or prove a higher ballistic apex. A 40 cm bar need never pass beneath the centre of mass. Separately report the maximum centre height in each window. Never score from animated poses.

Use the race and teaching roles for both bodies on all 100 starts. The primary comparison here is the 12 and 40 cm readings with the same flat marker. Also show the same decomposition for the paired real 12 and 40 cm hurdles, conditional on two verified jumps. This is a selected subset. Estimates and their paired standard errors are in cm. Where the window is missing report counts explicitly, exclude such pairs from geometric averages and include their outcomes in the main analysis. The measurement is secondary and will not guide further training or choices. If a runner fills both roles it is still a single policy.

`tools/classroom.py` retains full precision measurements and an exact sampled pose for each window in addition to its 50 Hz playback frames. `tools/posture.py` verifies and aggregates the measurements. Use the peak view to inspect the individual cases. The three freeze frames represent their own separate times. The race replay remains synchronized.
