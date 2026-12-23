# Take a vote and play the evidence

This offline film room pairs a show-of-hands question with each verified short film. Use it locally from a checkout. It keeps one class prediction per clip in page memory. Reload to clear it. The questions, frames and results are fixed, and a vote cannot change a run. For live intervention with real physics see [Arena](../arena_runtime/).

## Three films for a 15-minute talk

The `--talk` cut requires the selected graduate from [stride-cues](https://github.com/waseem-m/the-impossible-olympics/tree/stride-cues/extras/cues), the recovery comparison from [athlete-teacher](https://github.com/waseem-m/the-impossible-olympics/tree/athlete-teacher/extras/teacher) and the timing experiment from [alternative-decisions](https://github.com/waseem-m/the-impossible-olympics/tree/alternative-decisions/extras/choices). The example uses sibling worktrees. In a combined checkout omit the source options. The optional live challenge is linked when installed.

```bash
./run -m theatre.build results/theatre/Talk.html --talk \
  --source cues=../../stride-cues/extras/cues \
  --source teacher=../../athlete-teacher/extras/teacher \
  --source choices=../../alternative-decisions/extras/choices \
  --source rival=../../rival-dev/extras/rival
```

Open with **The invisible hurdle**. Ask for a prediction, reveal the four counterfactuals and use the cohort to put the unusual graduate in context. Explain the decision problem, PPO and equal practice budgets. Play **The comeback** and distinguish recovery from a new personal best. Invite one opponent timing choice, then play **The rival rewinds**. Mention the sampling reversal. Close with **Final reveal**. Use 1 and 2 in the scoreboard to contrast a preassigned failure with all 192 starts against both opponents. Save the remaining films for discussion.

## Start

Run from `extras` with Python 3.10 or later, FFmpeg and ffprobe on the executable path. These commands need no training archive, GPU, browser account or running service. Use a new output filename each time.

```bash
./run -m theatre.build results/theatre/Screening.html
./run -m theatre.build results/theatre/Screening.html --verify
```

Open the generated HTML in a local browser supporting H.264 with AAC. Keep it in place with the videos, fonts and study notes. The page embeds its controls, audience prompts and preview frames, and points to adjacent resources using relative paths. An individual study file opens as Markdown. A browser may offer to download it.

The original **Red light, green light** and **Graduation day** are available in a checkout with the Academy. The room discovers additional films from the installed branches. Missing sections stay out. An existing film must have a valid digest, frame count, dimensions and duration. The builder checks the screening copy's link to the master, then extracts the appointed frame directly with FFmpeg. A byte-for-byte page check needs the same FFmpeg version and paths. Each study supplies a separate simulator audit.

### Screen across feature branches before merging

Specify a package folder outside this checkout, once per section, with `--source`. Select a full-resolution master with `--film`. Its JSON receipt must be beside the video. Otherwise the builder uses the 720p screening copy. The output location is the base for relative links. Use the same arguments when verifying. The example assumes a sibling worktree called `rival-dev`.

```bash
./run -m theatre.build results/theatre/Rival.html \
  --source rival=../../rival-dev/extras/rival
```

## In class

Bookmark any film for a quick launch. The filename without its extension follows a hash in the page address, for example `Screening.html#Graduation_Day`. Selecting a different film updates that address in browsers that support local history changes. A missing chapter returns to the first film. Direct links never include the vote or the revealed result.

Use **1–4** to record a prediction before playing. Use **Space** for playback, **S** for slow motion, **F** to enlarge the video, **←/→** to skip five seconds and **R** to show or hide the evidence. **P/N** moves between films. Clips have no autoplay between questions. Press **?** for controls. Sound contains effects. All motion and numbers come from development runs. Highlight selection is disclosed beside the title. The two controls in the original Academy compare curricula on the same number of training steps. A film can still show an unusual individual race. Use the study evidence for general claims.

## Verify

```bash
./run -m unittest theatre.test_theatre
./run -m theatre.rehearse results/theatre/Screening.html
```

The optional second command uses a temporary profile in an installed Chromium browser. It tests local video metadata, attached posters, programme changes, seeking, speed, prediction and reveal controls at 1440 × 900, 1280 × 720 and 390 × 844. It makes a temporary test file beside the page and leaves its input untouched. The film room makes no remote requests. The athlete art, type and sound follow the [project credits](../CREDITS.md).
