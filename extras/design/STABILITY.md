# Retaining an upright gait

The first medley continuation finished 6/12 of the development races at the last checkpoint. During that training, 276,641 of 1,835,008 time steps were on ice, and 297 of 1,339 completed practice episodes survived. Most attempts failed before experiencing the whole event. Additional training also damaged several good specialists.

Use smaller changes to the policy and a little less exploration near these candidates. Train the medley at its ordinary public schedule in most episodes. Also try higher costs for vertical and angular velocity with an increased survival term for a second continuation. Training still uses the announced world and time remaining. No change to actual dynamics, speed or evaluation schedule. The athlete only sees its own simulation. Retain strict gait, distance and conventional completion as distinct outcomes.
