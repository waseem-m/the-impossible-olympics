# Could a foot pass through a box between physics samples?

MuJoCo supplies physical contacts. The separate capsule checks in CONTACT.md check the recorded poses. Add a secondary geometric test for the high races selected under those rules, retaining the same decisions and records. It makes no change to the physics, replay or score. In particular it cannot certify the actual continuous trajectory of a real robot. This test is simulation engineering.

## Interpolation convention

Between adjacent stored poses let the two root slides and seven hinge angles vary linearly, without angle wrapping. Compute the exact capsule axes of this articulated pose with forward kinematics. Each lateral coordinate stays inside the width of the box. Let `d(t)` be the shortest distance from one axis segment to the rectangle in side view, minus its radius. A nonpositive distance means touching or overlap. A sphere sweeping along a segment gives the capsule.

On a time interval rescaled to length 1, either endpoint of the capsule axis moves at speed at most

`L = norm(Δslides) + sum_j R_j abs(Δangle_j)`.

Both slides precede all hinges and have orthogonal directions. Starting at the endpoint, take the straight lengths to the nearest hinge and then back along the chain to the ancestor hinge j. Use the larger endpoint distance for the first length. These lengths are fixed on rigid links. Their sum R_j bounds distance to hinge j at every pose. An angular velocity contributes at most its magnitude times this radius. The triangle inequality gives the bound. All points of the segment obey the same bound by convex combination. Taking the minimum distance to a fixed solid rectangle preserves the Lipschitz bound.

Since `d(t) ≥ d(0) − t L` and `d(t) ≥ d(1) − (1−t) L`, their average `(d(0)+d(1)−L)/2` is a lower bound throughout. Check each link. If every bound exceeds 0.00000001 m the interval passes. Otherwise evaluate the midpoint and subdivide, halving L for each half. Stop on a clearly negative sample, a positive certificate, 16 subdivisions in depth or the sampling budget. An uncertain interval is explicitly unresolved. Check the bound against the endpoint differences. Computation uses double precision with a small margin, not formal interval arithmetic.

Report counts for the **already credited** jumps. Include any inferred overlap and uncertainty. The difference between a sampled recorded clearance and the conservative lower bound need not be small. These bounds concern a particular interpolation between ticks. The separate timestep sensitivity check reruns the real simulation at different integration resolutions. Neither check becomes a way to select finalists.

