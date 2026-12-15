# Choosing methods for The Impossible Olympics

This guidance applies to future work. The [running study](finals/COURSE.md) and [specialist study](extras/METHODS.md) document the methods actually used. Their experiments and results remain fixed.

## Sources and claims

The [project brief](https://teddylazebnik.com/files/haifa_rl_course/final_project.pdf) asks for course mastery and a project aligned with the course on page 1. Page 2 calls for algorithm selection informed by research, encourages innovative combinations and expects comparison with existing work. The three pages give neither a closed list of methods nor blanket permission for every external algorithm. The following is our project interpretation. Any later explicit instructor directions take precedence.

| Source | How to use it |
| --- | --- |
| [Haifa 2027](https://teddylazebnik.com/academia/courses/haifa-rl-2027.html), [Haifa 2026](https://teddylazebnik.com/academia/courses/haifa-rl-2026.html) or [ACML RL](https://acml.teddylazebnik.com/rl-course/) | Anything supplied there is eligible, including slides, explanations, labs, games, exercises and code. Cite the relevant page, slide or example for each teaching claim. |
| A reading, paper, textbook or example explicitly linked by one of those sites | Eligible with attribution. Record both the course link and the part used. Describe material that only appears in a reference as course-linked. |
| Other published work and documented online methods | Consider as a research extension. Cite the original method, explain the problem it solves and its relationship to a course concept, and compare it with a course baseline under a fair budget. Report extra assumptions, tuning costs and failures separately. |
| An idea with unclear provenance or mechanics | Leave it out until we can explain, test and attribute it. |

The two Haifa pages were unavailable during this review. The project brief and course structure were checked in the original saved PDFs alongside the archived site guide. ACML's live course page lists Pirates War RL with partial observability and multi-agent play. Page 2 of the [Haifa course structure](https://teddylazebnik.com/files/haifa_rl_course/course_structure.pdf) lists debugging multi-objective multi-agent models. These establish topic relevance. Specific learning rules still need their own evidence.

**Separate the parts of a method.** MuJoCo contacts, rendering, replay and logging are engineering. Sensors, rewards, disturbance limits and opponent information define the problem. A new learned opponent, policy update, training schedule or theoretical guarantee needs a methodological justification. Parallel independent race lanes alone do not establish strategic interaction.

## First proposed test — Can a rival time a disturbance better than a clock?

Freeze a development biped and let a rival choose **when** one weak-leg interval starts. Use the existing 20-second simulation, 35% left drive and seven-second interval. Retain the two-second public warning and reserve at least two seconds after restoration. For example, allow the rival to announce once between seconds 1 and 9 at fixed decision ticks. Announcing at second 3 reproduces the usual 5–12 s intervention. Force the last legal choice if the rival waits. A fall before the scheduled change stays in the analysis.

1. **Start with controls.** Compare the usual schedule, a uniform random choice, the strongest fixed time selected on development data and a rule based on foot contact. The rule is a hand-designed stress test.
2. **Train one side only.** A PPO policy sees the time, torso motion and foot contacts and chooses wait or announce. Reward it at the end with negative total forward displacement. Freeze runner weights and disable runner exploration. The rival faces a stationary control problem with a possibly partial observation. The PPO update is course-covered. The rival's task is an original application.
3. **Test the timing claim.** On new paired development starts, compare the learned rival against the best fixed time and against its own announcement times randomly reassigned across starts. Prespecify the forced deadline for a pre-announcement fall. The shuffled control preserves the distribution of scheduled times while breaking their connection to the runner's state. Pair by start, freeze choices before testing and replicate rival training across seeds.
4. **Measure consequences.** Report displacement, finish rate, falls before exposure and distance in the first two seconds after restoration, using the difference between the two endpoints. Keep the distance fixed after a fall. Report assignment and actual exposure separately. Test transfer to a second frozen runner. A strong rival exposes a weakness. Demonstrating improved robustness would require a separate athlete-training comparison.

## What would require a further research argument?

[Pinto et al. (2017)](https://proceedings.mlr.press/v70/pinto17a.html) train a protagonist and a disturbance-producing opponent. Alternating updates, self-play and minimax claims each require separate justification. A timing rival against a frozen athlete cannot establish an equilibrium or reproduce that full procedure.

SAC and TD3 remain candidates for a question about continuous-control sample efficiency. First check whether the exact update appears in the three sources or their readings. Otherwise mark it external. Compare equal environment steps and tuning opportunities, report compute and use independent training seeds. Keep PPO as a reference. Prioritize the timing experiment because it directly tests the sensitivity observed in the biped races.

This is a proposal only. Keep any new pilots separate from the completed studies and the original evaluation bank.
