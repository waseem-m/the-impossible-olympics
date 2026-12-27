# Population Arena

Watch complete populations learn, regress and recover on one track. This is a local presentation tool for **frozen policies**. The archived races, newly computed exhibitions and official evidence occupy distinct views.

![Critic II on a 48 m hard exhibition course with a separate validation chart](preview.jpg)

## Present

On the configured research laptop run `./extras/population/play` from this branch or open [the local player](http://127.0.0.1:8729/). The **Show** button starts a guided sequence. For a fully offline rehearsal, open the generated **Population Arena.html** in desktop Chrome. It embeds scenery, charts and a curated set of real trajectories. No network or Python process is needed for that edition.

The launcher uses a separate Chrome profile with Canvas 2D for this laptop. Use `play --offline` for the standalone copy or `play --webgl` to test hardware acceleration. The ordinary browser URL prefers WebGL 2 automatically. Both renderers use the same capsule endpoints and race clock. Under simultaneous training load, the desktop Canvas test at 1920×1080 measured 24–27 frames/s for 112–266 entries and about 6 frames/s for 3,040. Use the last scene for a short slow-motion or paused comparison. These are local measurements. The stored trajectory sampling rate is 50 Hz.

| Scene | Try this |
|---|---|
| Evolution | Start with walker1 and walker3. Press **A** for automatic progression. The two policies share the same starting weights and training seed. Their survival reward is 1 or 3. Use the two clocks independently. The selected historical checkpoints are rounds 832 and 1,280. Watch through round 1,536. |
| The Academy | Show the seven methods at 24 common ages. There are 112 career entries from 16 paired seed keys. Within a seed the same initial weights appear in all seven arms. Per-method playlists add their available checkpoints. |
| Robustness | Predict the outcome for each middle hurdle. Move from 11.75 to 13 to 13.5 to 13.75 metres. **Slow motion** follows the selected athlete. A different gap changes both the approach and the remaining runout to the third bar. |
| Critic capacity | Compare at fixed continuation budgets, then switch to the sealed validation choices, individual nominees or frozen references. Choose II or III explicitly. Compare successful pace on joint finishes. Only a completed study can display its independent evidence. |
| Shared lane | Press **V** to collapse the colored bands onto a common surface. Click an athlete or choose one from the field. Shift-click adds another. **G** overlays the preceding age or the frozen parent. |
| Audience experiment | **Custom race** uses fixed-distance rules. Select compatible athletes and adjust the start and zones or obstacles. Try the first three, then submit the full field. Cancel removes the custom playlist and queued-only demand. Existing trajectories stay cached. For mid-race interventions use the [Live Arena](../arena_runtime/README.md). |

**Space** pauses or resumes. **R** restarts. Use **[** and **]** for checkpoints and the arrow keys for race time. **F** toggles fullscreen and **C** toggles cinema. **1**, **2** and **3** switch modes. A click on a plot point opens the corresponding demonstration at that age. Coincident points expose the other members. An aggregate selects its matching group and highlights a member. It never simulates an averaged policy.

## What to say about the evidence

- Official Biped hurdles are 24/48 m with 12/24 s administrative limits. Cat hurdles are 80/160 m with 30/60 s. Runs are 50/100 m for Biped and 110/220 m for Cat with 40/80 s. The existing simulator determines contact, legal passage, landing, fall and finish at the physical time step.
- Exhibition trajectories show one or more illustrative resets. Even on a chart click, the replay uses its own exhibition scenario. It never reveals a confirmation start. The spacing series is an explicitly identified development diagnostic. The separate archive menu plays historical recorded poses with their original observation protocol.
- Replay poses contain measured MuJoCo capsule endpoints sampled at 50 Hz and the exact terminal instant. The codec verifies reconstruction below 0.5 mm per coordinate. Screen interpolation and decorative helmets have no scoring role. Distances use the physical root. Shared-lane mode has no horizontal or vertical offsets.
- Each point on an official learning curve uses the matched panel at that training age. Dots with no successful race have undefined pace. Paired pace requires 20 joint finishes and is the ratio of mean course speeds minus one, versus the corresponding frozen parent. Means show available seeds with the min–max range. The descriptive frontier uses completion and successful pace. Promotion, uncertainty tests and champion decisions belong to the original scientific reports.
- Critic II contains 21 careers. III supplies the remaining six 256-wide continuations for Fast Living and Living2. The import reads full verified age markers and locks as they appear. The value function influences learning. Only the trained actor runs. Age means continuation decisions for inherited policies. Development, validation, training probes and closed confirmation are separate. The same 3 continuation seeds are reused. Combined views are descriptive because the parent histories and practice distributions differ.
- Repeated-start crowds hold obstacle geometry fixed while changing matched initial conditions. A distinct-history crowd contains related checkpoints. The catalog deduplicates identical replay inputs, including common initializations, without deleting their career labels. A checkpoint-file identifier does not establish behavioral independence. The old 12.8 s Cat clock saturates at zero on longer exhibitions. HPO cohorts are fixed at catalog creation and explicitly conditioned on checkpoint availability.

## Rebuild and check

Source lives on its own feature branch. The exporter needs the private research workspace. The original archives, generated replay cache, offline HTML and movie masters remain outside Git. The player has no external asset or library dependencies.

1. Keep the campaign checkout at `rl-matrix` (the [Critic III source](https://github.com/waseem-m/the-impossible-olympics/pull/42), revision `d74636e`) and the corresponding research worktrees. The fixed-distance adapter, controller loading, benchmark definitions, training sidecars and original judges are reused. Source snapshots are read-only. The project Python environment and the versioned input archives named in `store.py` and `inventory.py` must be present. Use `POP_ENGINE` for a different location of the same simulation source.
2. Keep the visualization checkout in `rl-population` next to the archives. SQLite, logs, grants and classroom files live in the sibling `rl-population-local`. The immutable bulk cache is under `/mnt/shared/Project_in_RL/rl-population/replays-v1`. This installation checks the mount and keeps 25 GiB free on shared and 21 GiB on Linux before starting new exports, including extra allowances above the existing 20 GiB floors.
3. From this directory run the following on a fresh setup. The catalog importer is idempotent. The archive command only encodes pre-existing poses.

```sh
./go -m population.refresh
./go -m population.archive
./go -m unittest population.test_population population.test_capacity
./go -m population.audit
```

4. The live installation uses the **existing** generic scheduler through a local service override. No duplicate dispatchers are needed. The single-use `priority.sh` transition is only for a fully occupied upstream critic gate with a verified idle generic dispatcher. It takes the shared lock and will refuse an active generic worker. The original priority driver and registration are retained. The evaluation slot token remains visible to the critic cgroup counter. Up to eight visualization scorers share the generic budget and yield between races. The original generic scheduler fills the balance and keeps its normal recovery rules. If an export fails, inspect its bounded retry record in the new queue and the evaluation log. Never clear a research lease.
5. For browser checks install Playwright Core 1.66.1 under the local output directory and use installed Chrome. The optional movie exporter uses FFmpeg with NVENC. On the presentation laptop `./services.sh` installs four independent user services for playback, incremental import, release checks and custom-only exhibitions after the global research cutoff. The last service checks all campaign services are inactive and their leases released before any post-cutoff exhibition work.

```sh
export NODE_PATH="$PWD/../../../rl-population-local/node_modules"
node check.cjs archive
node check.cjs core
node check.cjs field
node check.cjs scale
node check.cjs field --desktop
node check.cjs incremental
./go -m population.portable
node check.cjs portable
```

The release observer performs these checks automatically as data become available. Scaling requires the three-mode and 112-career tests to pass. It adds 40 matched starts and the distinct historical cloud. The portable page is regenerated on completion of Critic III. Browser check results and screenshots are in `checks/`, the verified MP4 files and shot receipts in `films/`. Use `./go -m population.audit` for a current integrity report. A missing or invalid identity, mismatched layout, inconsistent reset or unavailable study is never substituted with a different result.
