# Can a graduate really run hurdles after a short apprenticeship?

**Separate acquisition extension · 22 December.** This is supervised transfer from another athlete. Keep Memory Coach and the original Academy unchanged. The first assisted student (3301, screening starts) finished 0/24 unassisted before practice, 14 after fixed demonstrations, and 21 after asking for actions on the student's own states with the original sensors. With preview and landing inputs it finished 23 after demonstrations and 20 after queries. With all extra features the corresponding counts were 23 and 17. Spring finished 21. One student gives a reason to try again. It does not establish a ranking. The second pilot student's assisted exam was still pending when we chose this comparison.

## Decisions before fitting

Use every remaining Academy graduate **3305–3316**, preserving 3301–3304 for design and earlier checks. All original final actors come from the verified library. Their earlier race records are already known. No selection within this group by score. The new starts **430000–430047** are separate from all teaching, screening and earlier exams. Keep Spring and each frozen graduate as reference points. Use the first start 430000 for the classroom film with the first new student 3305. Do not substitute a different student or start if it fails.

Repeat the exact [32-round teaching schedule](APPROACH.md) in four paired cells. Compare fixed **demonstrations** and **queries**, each on **original** observations or with **preview** and landing features. Hold the number of training decisions, update counts, teacher labels, student architecture, assigned seed and optimizer fixed. Numbers of episodes vary with falls. Sampling with replacement gives more presentations than labels. Report both. Reuse the exact training and validation code and check sample streams, teaching actions, lesson costs, observer dimensions and unassisted trajectories. The preview map combines cues, making its gain a test of the package.

Focus on the last checkpoint. Test once at round 0 (frozen), then 4, 8, 16 and 32. Use legal pass fractions and pair by student and reset. Three primary differences in percentage points:

1. Original observations, queries minus frozen. Can this original student architecture acquire the task under supervision?
2. Original observations, queries minus fixed demonstrations. Did seeing mistakes help?
3. Under demonstrations, preview minus original. Was the extra information helpful when leaving the path could be especially costly?

Use paired crossed bootstrap intervals over both students and starts with 24,000 draws, RNG 643322, two-sided tail probabilities 1/120 and 119/120 per comparison. Report individual students, conditional legal finish times, disqualifications, mean number of consecutive legal bars, failure modes, and descriptive interactions. Include the teacher separately on exactly these starts. Report training hours and teacher queries, and count the shared teacher ancestry separately. A graduate with expert labels is not an equal-resource replacement for PPO. Selection on pilots and reusing pre-trained graduates limit the result. Improvements demonstrate assisted acquisition. They do not identify the effect of the original curriculum versus learning to imitate from scratch.

Require every original-input student's final actor to work with the extra input columns physically removed and the original Academy examiner. Reapply all original 2 ms rules and check equality of poses and verdicts. Keep all samples. The additional teacher and training-only explanations are attributed external methods in [the pilot design](APPROACH.md). At test the students act alone.
