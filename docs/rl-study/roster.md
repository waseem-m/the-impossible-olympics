[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# B1 · Who is who?

A nickname identifies a role in a particular experiment. An **arm** is a training rule. A **seed** creates one realization. A **checkpoint** stores that realization at a particular training age. Reusing one checkpoint in 100 races produces 100 observations of one controller. Switching its sensor to a constant creates another evaluation condition. Neither creates an independent training history.

## The historical exhibition roster

These are PPO controllers. All performance entries in this first table use the 100 matched development starts 94001–94100. For jumping, read mean verified jumps and fraction with all seven on the **high** layout. Physics entries use survival and distance on the listed track. For Switch and Stride see the multi-event table below. Pool entries use centre-of-mass displacement. This is a frozen selection of athletes. Their extra tuning opportunities differ.

The cost stops at the checkpoint actually used. It includes the parent chain given by [ledger.py](../../extras/ledger.py). A shared ancestor is an accounting dependency, so adding these rows double-counts it. The [full ledger](ledger.md) gives each parent, seed, full run budget and settings.

| Athlete | Checkpoint | Track | Practice | Parent | Decisions | Score |
|---|---|---|---|---|---|---|
| Blitz | Blitz | cat | Flat track | legacy | 4,915,200 | 0.00 jumps, 0% all 7 |
| Gauge | flying/repeat/1152 | cat | Height specialist | finish/usual/128 | 13,959,168 | 6.28 jumps, 70% all 7 |
| Vault | flying/gauge/384 | cat | High specialist | finish/usual/128 | 12,386,304 | 5.92 jumps, 68% all 7 |
| Stride | Walker | walk | Flat track | legacy | 3,080,192 | 0.00 jumps, 0% all 7 |
| Leap | allowance/room0/1280 | walk | Height specialist | horizon/fast/256 | 11,796,480 | 3.14 jumps, 0% all 7 |
| Spring | cadence/long/1280 | walk | High specialist | horizon/fast/128 | 13,893,632 | 4.89 jumps, 27% all 7 |
| Stride | Walker | earth | Flat track | legacy | 3,080,192 | 94% upright, 72.45 m |
| Tempo | physics4/earth/1408 | earth | More Earth | physics2/balance/1920 | 9,895,936 | 86% upright, 75.79 m |
| Switch | balance/steady/896 | earth | All conditions | physics8/branch/1920 | 19,857,408 | 100% upright, 62.41 m |
| Orbit | balance/moon/640 | moon | Event specialist | physics6/moon/768 | 11,468,800 | 83% upright, 57.67 m |
| Glide | balance/iceFree/1152 | ice | Event specialist | physics4/ice/896 | 11,206,656 | 71% upright, 48.39 m |
| Relay | noise/legLow/896 | leg | Event specialist | physics8/open/2048 | 20,119,552 | 88% upright, 52.23 m |
| Flux | timed/mixExact/1408 | mix | Event specialist | physics8/medley/128 | 15,400,960 | 75% upright, 46.70 m |
| Point | Root | pool | Root reward | legacy | 1,048,576 | 0.82 m |
| Centre | COM | pool | Body reward | legacy | 1,048,576 | 5.95 m |
| Surge | swim2/lane2/640 | pool | Body + lane cost | fresh | 1,310,720 | 7.04 m |

### The 20-second biped fields

| Event | Lane 1 | Lane 2 | Lane 3 |
|---|---|---|---|
| earth | Stride · 94% upright, 72.45 m | Tempo · 86% upright, 75.79 m | Switch · 100% upright, 62.41 m |
| moon | Stride · 0% upright, 22.48 m | Switch · 81% upright, 49.40 m | Orbit · 83% upright, 57.67 m |
| ice | Stride · 0% upright, 21.21 m | Switch · 70% upright, 42.51 m | Glide · 71% upright, 48.39 m |
| leg | Stride · 0% upright, 17.97 m | Switch · 66% upright, 36.06 m | Relay · 88% upright, 52.23 m |
| mix | Stride · 0% upright, 22.48 m | Switch · 52% upright, 38.98 m | Flux · 75% upright, 46.70 m |

Orbit, Glide, Relay and Flux specialize respectively in Moon, ice, weak-leg and mixed physics. Tempo is an extra Earth continuation. Switch covers all worlds. The same generalist faces a different specialist on each track. The specialist film names are defined in [choices.json](../../extras/design/choices.json). Stride appears twice above because it has two roles. The ledger names Walker, COM and Root correspond to Stride, Centre and Point. For other frozen controllers, [events.csv](../../extras/results/analysis/events.csv) carries the exact source under every label.

### Ancestors and rival pool

The frozen 80 m runners have their own competition names. Scores below are proportions qualifying on the seven families together, from [the 80 m results](../../extras/sprint80/data/summary.csv). Vault40 is Vault with its sensor held at 40 cm. The same holds for other fixed readings.

| Name | Checkpoint | Decisions | Role | Qualifies |
|---|---|---|---|---|
| Vault | flying/gauge/384 | 12,386,304 | parent | 69.4% |
| Gauge | flying/repeat/1152 | 13,959,168 | reward pool | 76.9% |
| Seven | finish/seven/1024 | 13,434,880 | reward pool | 82.0% |
| Usual | finish/usual/1024 | 13,434,880 | transfer | 82.9% |
| Pace | sprint/pace/768 | 11,337,728 | reward pool | 84.7% |
| Repeat | finish/repeat/1024 | 13,434,880 | transfer | 79.9% |
| Varied | finish/varied/1024 | 13,434,880 | reward pool | 66.3% |

### Family trees

Arrows below mean **weight inheritance**. A suffix such as /128 is a saved update within its own training stage. Numbers are local to a run. The stage may continue after that snapshot.

```mermaid
flowchart TD
 B["Blitz, 20 s"] --> J["adaptive1/jump/1280"]
 J --> R["recover/stop/1088"]
 R --> P["sprint/pace/768"]
 P --> U["finish/usual/128"]
 U --> V["Vault · flying/gauge/384"]
 U --> G["Gauge · flying/repeat/1152"]
 V --> S["Height inputs neutralized"]
 S --> A["Safe"]
 S --> F["Fast"]
 S --> W["Win"]
```

```mermaid
flowchart TD
 B["bound/six/2048"] --> T["runup/track/1024"]
 T --> R["reserve/again/384"]
 R --> Q["stride/rapid/512"]
 Q --> H["horizon/fast/128"]
 H --> E["Spring Early · cadence/long/1280"]
 H --> H2["horizon/fast/256"]
 H2 --> L["Leap · allowance/room0/1280"]
 E --> D["Spring Late · cadence/long/1792"]
 E --> P["Early + PPD"]
 D --> C["Late + Copy, KL or PPD"]
 E -. teacher .-> C
 E -. expert labels .-> A["Separate Academy or fresh students"]
```

Spring and Leap share early training. Neither starts at Stride. The ordinary running specialists have a different ancestry through Walker and physics2/balance/1920. The Academy starts independently. The arrow to the expert students transfers actions only.
