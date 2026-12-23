# What if the athlete could pick its response?

**Exploratory development pilot · 22 December 2026.** This is a separate defence experiment. Freeze Relay, the [PPO rival](https://github.com/waseem-m/the-impossible-olympics/blob/timing-rival/extras/rival/PROTOCOL.md) and the [feedback student](https://github.com/waseem-m/the-impossible-olympics/blob/alternative-decisions/extras/choices/PROTOCOL.md). Use no challenge starts or scores from either study. Ask whether self-teaching can make Relay more robust against a rival who chooses when to switch off most of the left motor drive.

## How to give a defender a meaningful choice

Relay already knows how to run. A two-second flag announces a seven-second interval of 35% left drive. At the warning choose **one** delay before passing that flag to the running controller. Choices are 0, 0.4, 0.8, 1.2, 1.6 and 2 s. The public signal always arrives on time. A delayed response temporarily masks only the upcoming left-drive flag and its countdown at the input to the motor policy. Once shown, the remaining warning time is accurate. Never change the impairment, postpone the loss of torque, hide the current motor condition or change the restoration flag. There is no delay for any other event.

The athlete sees its own 18 body and clock readings at the warning. A future selector would see **one** such vector and produce one discrete choice. No future outcomes, rival identity or start keys enter the student. The earlier portion of the gait and every clean run remain identical by construction. Once the timing rival has acted the defender cannot influence its choice. This permits an exact full-information comparison. Running all alternatives from reset is additional compute.

## Screen before fitting a student

Use 48 consecutive new development keys 377000–377047. Alternate the **first** trained parent PPO rival (7101) and its first reached-advice student (7101). Separately permute those assignments across the same keys with RNG 57019. This controls how often each warning time occurs. Run all six responses to both schedules in independent 20 s MuJoCo races, including early failures. Count the initial execution, any duplicated assignments and every additional alternative. Check trajectory identity through the warning, equality of the no-delay outcome with an uninterrupted live opponent run, and delivery of the weak commands.

Compare distance averaged over **every** reset, survival, metres in the two seconds after restoration, the best single delay in hindsight and the per-run oracle. Lower is worse for the athlete. An improvement only over an especially poor default could be cheap to obtain. Prefer a constant delay if it captures the benefit. The oracle sees the future. It is a bound on these choices.

Continue to a small learning comparison if the best response per start beats the best fixed response by at least **3 m on average** in the responsive condition, or if a nonzero constant delay beats immediate response by **3 m** there. Freeze new training starts, held-aside rivals, comparisons, compute and test keys before the next stage. Do not learn on this screen, change the original scoring, or report the selected gain as generalization.

This combines a one-step decision problem with [course PPO](../../METHODOLOGY.md) opponents. The public flag filter and simulation rewinds are project engineering. Learning from outcomes of unchosen responses is a research extension. It is a way to test adversarial practice with the athlete's own alternatives using little new training. It cannot support claims about an equilibrium, adversarial co-training of the gait network or transfer to other bodies.
