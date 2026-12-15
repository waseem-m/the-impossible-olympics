# The Impossible Olympics · Specialist events

**Open [WATCH.html](../WATCH.html) after downloading the repository.** It is a local gallery of the hurdle, swimming and biped films. For questions and slow motion open the [player](../demo/videos.html). The [field lab](../demo/index.html) lets you explore recordings in the browser.

| Event | Race | Try it |
|---|---|---|
| Swimming | [Three swimmers](../demo/films/race-pool.mp4) | [Change what counts as forward motion](../demo/swim.html) |
| Hurdles | [Cat](../demo/films/race-cat.mp4) · [Biped](../demo/films/race-walk.mp4) | [Choose a height](../demo/height.html) · [Follow a full course](../demo/practice-course.html) |
| Height response | [Gauge](../demo/films/gauge-jumps.mp4) · [Leap](../demo/films/leap-jumps.mp4) | [Check the measured response](results/analysis/response_summary.csv) |
| Changing physics | [Moon](../demo/films/race-moon.mp4) · [Ice](../demo/films/race-ice.mp4) · [Weak leg](../demo/films/race-leg.mp4) · [Medley](../demo/films/race-mix.mp4) | [Remove the warning](../demo/weather.html?event=leg) |

The [specialist report](output/pdf/Specialist_Events.pdf), [scorebook](../demo/scorebook.html) and [analysis tables](results/analysis/) cover a separate set of 100 common starts. All eight race films use development start 81001. The [methods](METHODS.md) explain the scores. [Selection](design/FINALS.md) separates the best high-course competitor from the demonstration of height adaptation. See the [earlier screens](results/checks/screens/summary.csv), [48-start rankings](results/selection/shortlist/rank.csv), [swimmer scores](results/selection/pool/summary.csv) and [final roster](design/choices.json).

## Run at the stadium

From this directory, follow the [Python setup](REPRODUCE.md) and [Live controls](live/README.md).

```bash
./play --event walk --audience
./play --event cat --lab 3 --audience
./play --event pool
./play --event leg
./play --replay ../demo/films/race-walk.mp4
./run tools/verify.py --edition github --replay
```

The smaller recordings and test inputs are separate from the experiment outputs. Use the pages under **`demo`** in this checkout. The HTML templates in `extras` and some links in the research notes require the complete archives, which include 1080p movies and all training checkpoints. See the [repository guide](../README.md), [reproduction instructions](REPRODUCE.md), [development record](notes/DEVELOPMENT.md) and [credits](CREDITS.md).
