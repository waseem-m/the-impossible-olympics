# Revision during the initial low-obstacle pilots

After the first training block was launched the user requested visible, high jumps and physical collisions. Make high hurdles the main obstacle events. Keep the low bars as a transfer check, including the original trials. During screening use several difficulty distributions and give the frozen baselines the same physical course for every comparison.

For the main event use seven fixed, solid, 11 cm deep MuJoCo obstacles, **30–42 cm high** (seeded integer centimetres), at the original positions. This is a large fraction of both robots' leg lengths. Additional challenge heights are exploratory. Position the actual collision boxes at their true heights. No assistance, impulse injection, motion templates, automatic jump action, regeneration or airborne animation. Both runners must act through their six original motors.

Keep whole-body clean passes. Separately count **verified jumps**. Require a clean pass, a flight spanning the first torso crossing, at least 80 ms of consecutive flight, and an upright foot landing. No jumping credit for an assisted bounce, stepping over a bar on one foot or tumbling through it. Use high-rate physical states for audit. Distinguish the simpler online learning signal (progress, high posture, foot clearance, velocity, clean passage, penalized contacts) from these outcome measures. Use the same measurement rule for each comparison. Explicitly check both the original course and tall obstacles with identical action sequences in the presence and absence of collision boxes. 

