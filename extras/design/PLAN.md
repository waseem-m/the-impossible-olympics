# Second stadium • specialist events

Research extension to Live, using new starts only for comparisons. The main report, five-event study, 20-second roster, earlier pilots and all standings stay frozen. The final Live snapshot is at source revision 73e35bc. This is a separate, exploratory project. The three sites in the main course audit constrain the learning methods here as well.

## Problems

1. Can HalfCheetah and Walker2d learn to clear a course, given both obstacle information and an objective that values clearance? The seven solid barriers use the existing Live hurdle generator (5–12 cm high, 11 cm wide, first centre at 8–12 m then approximately every 10 m). Relative sensing is permitted. Record clean clears out of seven, contact, progress, finishing and the existing walker gait diagnostics. Passing requires the whole body. The fast way through an obstacle can involve hitting it.
2. Can the biped survive an abrupt Moon (25% gravity), Butter (5% sliding friction on *both* contact partners), or Sleepy (35% left-leg drive) and the return to Earth? Apply at 5 s and restore at 12 s. Also test unchanged Earth and a medley of Earth / Moon / Butter / Earth in five-second quarters. Report time upright, 20 s finishes, movement, loaded lead changes and falls. Preserve the original stricter gait target as a separate measure. A biped has no permanent rear leg. The impaired side is fixed and identified.
3. Can a swimming specialist beat the old Swimmer pilots? Always compare forward displacement of the centre of mass of the entire three-link robot over 20 s. Audit the root-point score and sideways drift separately. Compare rewards and policy inputs.

## Rules fixed before specialist development

- Use continuous diagonal Gaussian PPO and two tanh layers per network. The initial parameters may be a previous development policy. Make any new observation columns zero at continuation so their initial effect is zero. Training uses sampled actions, evaluation the clipped means. No extra control logic, shaped animation, imitation data or off-policy learning.
- The 20 s horizon is 400, 2,500 or 500 actions for cats, bipeds or swimming. End Walker2d on its first standard fall and freeze the result. Do not restart a failed entrant for points. Show complete runs. A longer Live run is extrapolation.
- Preserve every run, including rejected trials. Use new training streams with start IDs in [10,000,000, 90,000,000). Screen on development keys from 90101, use a disjoint validation block from 91001 for choosing the lineup. Use 81001, the existing Live default, for the films. Reserve 94001–94100 until lineup and endpoints are locked. These are new extension keys, separate from any bank in the original experiments.
- Compare to frozen athletes on identical starts, obstacle placements and schedules. Include controls for additional practice, information or reward at matched further training budgets. Repeat selected recipes with more than one continuation seed. Keep training-seed variation distinct from evaluation-start variation. Document search and parent costs. Results for one selected controller describe that controller only.
- Never tune on the new comparison block. Specify final selection and interpretation before running it. This extension makes no change to the original scientific claims.

