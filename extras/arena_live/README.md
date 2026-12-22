# Interactive Arena

Download [Arena.html](Arena.html) and open the saved file in a current browser. It is a self-contained player. The GitHub source view cannot run the show. No internet, Python, local server or training is required for playback.

**A 60-second classroom challenge.** Select **Sprint vs jumps**. Ask whether high hurdler Spring can outsprint flat-track specialist Stride when the hurdles disappear. Record the audience's pick and press **Start race**. Watch the gap and use **Finish** to slow down the last 2.5 s. Try **Earlier self** for two stages of Stride's development or **Cat vs biped** for a cross-body exhibition. For a projection fallback, play [Beat the Sprinter](screening/Beat_the_Sprinter.mp4). The 35.7 s clip includes Blitz and a magnified replay of the two bipeds on the first key.

The race is assembled from independent MuJoCo trajectories. A new lineup never changes another athlete's motion. The shipped file contains 176 lanes, 18 distinct checkpoints, two development starts (380001 and 380002) and seven events. The player lets you choose any two or three distinct compatible entrants, a starting key, a prediction, speed and replay. Use **Save lineup** for a settings and digest receipt. Click the track to pause. Arrow keys step by 20 ms, R resets, F expands on supporting browsers.

| Event | Entrants | Physical setting |
|---|---:|---|
| Earth Dash | 15 | Original ground and gravity |
| Moon Bounce | 15 | 25% gravity from 5 to 12 s |
| Butter Track | 15 | 5% sliding friction from 5 to 12 s |
| Sleepy Leg | 10 bipeds | 35% drive on left thigh, shin and ankle from 5 to 12 s |
| Medley | 15 | Earth, 25% gravity, 5% friction, Earth in consecutive 5 s intervals |
| High Hurdles | 15 | Same seven collidable 30–42 cm bars in every lane |
| Freestyle | 3 swimmers | Forward centre-of-mass travel in independent water |

### What the pictures mean

* The camera opens on 40 m of track with the start 17.5% from the left, tracks after 25 m and widens for separation. The pool uses a shared scale that fits lateral drift. Both translation and rotation of every body come from recorded MuJoCo geometry. Helmets, labels and shadows are illustrative.
* The player stores the 50 Hz poses plus any earlier terminal instant. Scoring uses original simulation results. Each exported pose is checked against capsule endpoints with under 0.5 mm tolerance per coordinate. Replay verification includes the source weight hash, exact initial state and trajectory hashes in [races.json](races.json).
* Finishers compete on displacement at 20 seconds. The nearest millimetre determines a tie. A biped that falls freezes. Cats continue through rolls under their own task rules. Swimmers use centre-of-mass displacement. A high hurdle finish additionally requires seven legal jumps under the existing [collision, flight and landing judge](../measure.py). A field can have no qualifier. The independent lanes cannot obstruct or draft behind each other.
* Entrants on the same body have identical starting poses and velocities within a key. Cross-body races differ in mechanics, sensing and termination. These two starts support an exhibition only. They cannot establish comparative learning or a population ranking.
* The cat profiles include Blitz, Atlas, Jolt, Gauge and Vault. Stride I is the earlier 2,097,152-decision checkpoint from Stride's continuation, whose last selected age was 3,080,192 decisions into that stage. Those ages exclude inherited practice. All existing weights stay frozen. Flat runners without range sensors still collide. Hurdle controllers on flat ground keep their original empty range readings. Cats get the current gravity and friction readings. A trained warning receiver gets two seconds of notice. Other bipeds see the channels native to their checkpoints. Cats use 50 ms control intervals and walkers 8 ms. Each uses its own simulator substeps. The athlete policy and each body's original observation convention remain fixed.
* The cross-event adapter, replay and artwork are engineering. No new learning algorithm is used here. See [methods](../METHODS.md), [scope](../../METHODOLOGY.md) and [credits](../CREDITS.md). Development exhibition only. The original scientific protocols, roster and historical media are unchanged.

### Rebuild or verify

Run from the repository's `extras/` directory using the [existing environment](../REPRODUCE.md). Set `OLYMPICS_PYTHON` to that interpreter if needed. The wrappers set paths and single-thread numerical defaults. Node 22 runs the offline tests.

```bash
./run -m unittest arena_live.test_capture
./run -m arena_live.verify
node arena_live/check.js arena_live/Arena.html
./live/run -m arena_live.package --folder replay --workers 2
node arena_live/check.js results/arena_live/replay/Arena.html
./live/run -m arena_live.broadcast --preview
./live/run -m arena_live.broadcast
```

The generator runs each compatible frozen actor and each physical course separately. This amortizes simulation across all possible fields. It exports the player and manifest to the named folder. To try your own development resets, supply one to six keys with `--keys` and use a fresh `--folder`. Use `--refresh` to rebuild only the page from that folder's recorded lanes. Generating a new reset requires Python and MuJoCo. The included HTML only replays the two represented resets.

The film generator asserts equality to the published lanes before rendering its first-key 1080p50 master into `results/arena_live/movies/`. It deliberately refuses to overwrite an existing film. The checked-in screening copy preserves all 1,785 frames and the encoded audio using [the project transcoder](../tools/screening_copy.py). The [film record](screening/Beat_the_Sprinter.json) and [screening record](screening/Beat_the_Sprinter-copy.json) link the two hashes.

The five Python tests include a trajectory-by-trajectory comparison with original Live for four supported lanes plus an independently integrated Medley cat. The Node regression exercises all embedded tapes, field changes, finish and key-moment playback, ties, disqualifications and camera bounds on a recording canvas. It does not certify a particular classroom browser or projector.
