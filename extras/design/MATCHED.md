# Separate responding from winning

The adaptive1/jump/1280 cat had a strong early height response, including a clear 40 cm barrier on 14 of 16 validation starts when accurately measured versus 6 with a falsely low reading. Compare it to controls from the exact same flat Blitz initialization on the same additional budget. The fixed endpoints use 1,280 PPO updates with 2,048 decisions per update.

- Read true height and range, hold the sensor at 26 cm while retaining range, or fill the entire approach channel with zeros. Same true, varying heights, same training reward and same architecture. Hold the seed constant within each triplet. The two extra triplets use fresh continuation seeds. Preserve the original selected training run and report it separately from those two repeats.
- Also give Blitz flat practice for that many decisions at the original continuation seed. With no bars the approach reward, clean pass bonus and contact costs are inactive. The posture cost remains. This is an extra training control. There is no flat activity in the main research experiment.
- Equal PPO budgets, physical commands and reset generators do not imply identical encountered obstacles. An impact can end a practice bout, so the number of actual encounters changes with the policy. Evaluation pairs each race exactly.

The other cat continuation family (catfinal) starts later, with existing height experience. Those three seeds test how continuing with the reading fixed differs from continuing with accurate readings. Keep that question distinct from the controls without earlier hurdle experience. Compare high, mixed and legacy low courses as appropriate. No original-study evaluation races enter any of these choices.
