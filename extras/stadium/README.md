# Stadium · The Impossible Olympics

Run **`./extras/stadium/play`** from this checkout on the research laptop. One fullscreen Chrome window opens with three events, a searchable athlete library and eight local films. Press **H** or click the project name for Home. Press **F** for fullscreen. The **?** button lists controls.

**Highlights** opens **Atlas wins upside down**. In this [historical bonus heat](../../finals/stadium/video/loophole.mp4), Atlas covers 62.37 m in 12.8 seconds on ice with 25% grip, beating Blitz and Jolt. Watch the middle lane. Atlas travels 61.95 m upside down. Then play **Atlas races three rewards** to compare training rewards on the same start. These recordings preserve the original distance scoring. Live Arena uses the corrected fall rules by default.

**Try it live.** Search **Athletes** for `6a20156b99` and pick **Race**. Leave Cat running at 110 m, set **Exhibition start** to **9**, then choose **Ice only** (0.18). Run once with **Fall detection** on, then return to **Setup** and switch it off. The same Atlas flips in both runs. With falls allowed, it finishes in 15.27 seconds. This is a separate live demonstration with a different start, grip and finish rule from the film.

![Home screen with a replay of Fast Living and the three modes](preview.jpg)

A standalone clone includes the [original classroom show](../../docs/tier1/START_HERE.html) and [Tier 1 player](../tier1/COURSE.md). This expanded application also needs the research archive and source versions below. No service or internet connection is required on presentation day.

## A short classroom tour

Choose **Guided tour** for six direct links. Start with a prediction, show the race and then inspect the evidence.

1. **How does a walker learn?** In Population Arena, play walker1 and walker3 from their initial policies. Use **A** for automatic progression, **[** and **]** for individual checkpoints, **V** to overlay the lanes and **G** to compare with a ghost.
2. **Who keeps running on ice?** In Live Arena, compare Leap, Switch and Flux. Press **Space** to run or pause. Apply Ice, change the strength, then restore the course schedule. Afterward use **Without changes** for the same lineup, start and course without your interventions.
3. **Can half a metre change the result?** In the Living and Fast Living replays, switch the middle hurdle between 11.75, 13, 13.5 and 13.75 m. These are matched demonstrations. One start cannot establish a reliability advantage.
4. **Can an athlete teach itself?** Play *The comeback* from Highlights. Keep the historical study separate from the corrected races.
5. **Does the critic help?** Pick a parent, distance and difficulty. Compare 64, 128 and 256 across Fast Living, Living2 and Mix2. Switch between fixed budgets, registered picks and frozen parents. Click a curve point to load its recorded checkpoint. Separate development, validation and independent confirmation in the panel menu. Use seed traces to check whether a mean hides a reversal.
6. **Can the audience beat PPO?** Choose Relay or Switch in Beat the Rival. Press **Space** to start and again to commit one intervention. A two-second warning precedes seven seconds at 35% drive on one leg. The shorter distance at 20 seconds wins. The learned rival's lane stays hidden until the call is locked. Review both timelines after the finish.

## What is live?

**1 · Live Arena** runs frozen policies and MuJoCo on this machine. One to three independent lanes share a physical setup and start. Position determines which running disturbances each athlete encounters. A manual override applies to all active lanes at the instant of the change. Pause to move or resize hurdles more than three metres ahead of the leader. The first legal finish wins. Each lane stops at its own finish, fall, disqualifying contact or timeout.

| Event | Primary | Extended |
| --- | --- | --- |
| Biped running | 50 m in up to 40 s | 100 m in up to 80 s |
| Cat running | 110 m in up to 40 s | 220 m in up to 80 s |
| Biped hurdles | 24 m, 3 bars, 12 s | 48 m, 6 bars, 24 s |
| Cat hurdles | 80 m, 7 bars, 30 s | 160 m, 14 bars, 60 s |

For **Biped running** or **Cat running**, choose a **Full track** preset in the course editor. **Low gravity** sets gravity to 25% of Earth, **Ice only** sets friction to 18% and **Low motor drive** sets the Biped’s left leg or the Cat’s rear motors to 35% power. Each replaces the existing zones from start to finish. Edit the factor before racing or use **Reset course** to restore the generated track.

**Fall detection** starts on each time you open Stadium. Turn it off in **Event** before a race to let every lane continue after falls or inversion. The setting stays visible during racing and replay, and persists for retries. Both distances keep their finish lines and timeouts. Hurdles still require clean clearance and a stable landing. This switch affects only Live Arena exhibitions.

Use **R** to restart. Live races use exhibition starts 0–9,999. The simulator preserves native policy clocks and uses the corrected elapsed time for recovery. It steps at the native cadence even in slow motion. Replays of your own races show the sampled screen poses. Leaving a race releases it. A long client stall pauses progression.

**2 · Population Arena** reads prerecorded trajectories only. It cannot submit a custom simulation. Choose Evolution, Robustness or Critic capacity. Fields distinguish training careers, training seeds and repeated starts. A policy can appear many times. Finisher speed is conditional on success. Historical recordings retain their original observations and judging. **Race selected athlete live** opens a new exhibition with that policy and the current fall setting. A recorded layout can be copied even when its original start is outside the exhibition range.

**3 · Beat the Rival** uses the original live 20-second timing game, its trained adversary and its own approved classroom starts. It runs with the original source in a local child process. This game has a different objective from the fixed-distance races.

**Athletes** opens the curated roster. Search by name, alias, method, parent, seed, age or checksum and filter by event, history or critic width. The presentation snapshot contains 4,726 event-specific entries representing 3,392 distinct weight hashes, 76 prepared fields and 4,790 distinct recordings. Only entries with a prepared field have a recording link. A critic nominee label identifies a registered pick. It does not certify superiority. Exhibition outcomes never update study evidence, selections or rankings.

**Favourites** saves individual checkpoints on the laptop. Click the star on a card, in **Details** or beside a starting lane. Click again to remove it. **★ Favourites** works with search, performance filters and the lane picker. The local file `rl-stadium-local/favourites.json` stores only catalog IDs, so different seeds, events and controller versions stay separate.

## Find a competitor by performance

Open **Athletes → Performance**, or change a lane in Live Arena and press **Performance**. The lane picker keeps its event locked. The library opens on Biped hurdles unless you already selected another event.

- **Try it**. Select the recorded Critic III field, 48 m and ordinary conditions. **Fast and reliable** orders finishers by speed with an editable 80% completion floor. In this snapshot 40 of 93 policies qualify. Change to hard conditions and none qualify. The best completion there was 115/144. Clear the floor and choose **Pareto frontier** to find the five non-dominated policies on that panel.
- **Choose a panel**. The recorded field is a subset of the same Critic III independent scenarios as the full field of 171 compatible policies. The latter includes historical controls. Each other study, development, validation, independent or supplementary panel stays separate. Reference rows retain their comparison-only role. All orders are descriptive and cannot update official selections.
- **Compare fairly**. Completion counts all attempts. Speed averages distance divided by finish time among legal finishers. Progress is the panel’s mean fraction of the course covered, including failures. Backward falls can give negative progress in the hurdle archive. **Most robust** selects all available tiers and orders by the lowest completion rate. With multiple courses selected, each threshold must hold throughout and each metric shows its minimum. A missing result excludes the entry from that comparison. Zero finishes give no speed. **Pareto frontier** retains ties and excludes a policy only if another measured policy in the filtered group is at least as fast and reliable and strictly better on one axis. Both axes require data.
- **Inspect a policy**. Use **Details** for exact decision counts when known, all available panels and any prepared recordings. Budgets are in millions of decisions for the checkpoint’s own training stage. A frozen comparator’s age zero does not mean an untrained athlete. Setting budget bounds excludes unknown counts. **Race** opens the selected policy on exhibition starts. A single selected distance and difficulty carry over. For combined filters the preview defaults to primary distance and ordinary conditions on the combined axes. Changing a lane preserves the current live setup.

The score snapshot links 2,507 presentation entries to 1,820 distinct event and controller configurations. The search lists each matching configuration once. Unmatched entries remain in the ordinary library. Identical weights with different clocks, observation adapters or events cannot borrow results. The supplementary panel uses the reported three-decimal speed and progress values. Other filters use underlying values before display rounding.

## Rehearsal and maintenance

Keep the project environment, weights, mounts and sibling checkouts in place. Launch from a terminal on Linux with Google Chrome available. The launcher selects the workspace's `.venv/bin/python` and limits numerical libraries to one thread. Closing the application window releases the local server. For troubleshooting, run `./extras/stadium/play --serve` and open the printed loopback URL. Use a single client. Press Ctrl+C to stop that server.

- The corrected engine and portable population reader come from `rl-correction413/extras` at `07c90066865d678d75d00896b735aa384339973d`. The timing game uses `rival-dev/extras` at `4d40da1552f8ee99976be9ea8ee2032a421149f2`. [Source bindings](bindings.json) check the required files on launch. Keep the original game separate because its source receipts cover older simulator files.
- The private catalog lives in the sibling `rl-stadium-local`. Compressed copies of verified recordings live under `/mnt/shared/Project_in_RL/rl-stadium/exhibitions-v1`. Live policies are loaded by registered identity from their existing storage. Never load untrusted weights.
- The first launch prepares a snapshot if missing. Use `./extras/stadium/play --prepare` to explicitly rebuild it when the replay indices are stable. Preparation reads the corrected and historical Population Arena archives, corrected common records, the fixed-distance and supplementary registrations, and the original roster. It refuses dirty or changing replay indices, validates packet hashes and checks storage headroom. Only complete prepared fields are included. Check the printed exclusion count before relying on a new snapshot.
- Run `./extras/stadium/play --index` after preparing or changing the catalog, then reopen the application. This reads the verified local presentation summary, supplementary registration, corrected v2 panels, training evaluation receipts and checked Final Robustness and Critic I–III tables. It writes an isolated score index beside the catalog and leaves the existing index in place if verification fails. Use `--prepare --index` to refresh both. A missing, corrupt or mismatched index disables performance discovery without blocking the players.
- Launches use the checksum-named snapshot selected by `current`. Playback needs no access to the campaign databases. Keep the shared drive mounted. Use `--research` separately to show archived controls in the library. The default presentation omits Academy.
- If a dependency is unavailable, use the [offline show](../../docs/tier1/START_HERE.html). The existing players and films remain in place.

Run the following from the checkout root on the prepared laptop. Browser tests use the existing Playwright installation and a dedicated local test port.

```sh
./extras/stadium/play --check-index -v
node --test extras/stadium/discovery.test.mjs
./extras/stadium/play --check -v
./extras/stadium/play --serve --port 8876
```

In a second terminal run

```sh
export NODE_PATH="$PWD/../rl-population-local/node_modules"
node extras/stadium/performance.cjs http://127.0.0.1:8876/
node extras/stadium/interaction.cjs http://127.0.0.1:8876/ --fields
node extras/stadium/rehearsal.cjs http://127.0.0.1:8876/ 30
```

The Python checks compare poses, stop times and verdicts with the pinned simulators. They also check native clocks, edits, integrity failures, isolation and one action per presentation entry. The interaction test counts actual foreground canvas redraws. The optional `--fields` pass opens each prepared field in Chrome. The longer rehearsal cycles through the modes and measures browser animation callbacks separately. Both are software checks. Rehearse the final display scale and keyboard on the projector.
