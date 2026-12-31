"""Run matched fixed-distance exhibitions with repository-supplied policies.

These are fresh simulations with the current judge. Only demonstration keys
are used. The races neither select checkpoints nor enter the research panels.
"""
import argparse

from actors import actor
from fixed_race import courses, lengths, sim
from tier1 import portable

# The two ordinary exhibitions and one hard exhibition from fixed_race/benchmarks.py.
# Keep a small allow-list instead of accepting arbitrary study or confirmation keys.
EXHIBITIONS = {
    "ordinary": (1722500000, "ordinary"),
    "alternate": (1722500001, "ordinary"),
    "hard": (1722500002, "hard"),
}
RUNNERS = {"T1": "Earth only", "T5": "Static", "T6": "Switching"}
HURDLERS = {"ordinary": "Standard", "randomized": "Randomized", "adversarial": "Rival"}
LAWS = {1: "gravity", 2: "friction", 3: "motor drive"}


def race(body, sport, card, key, tier, block):
    """Match initial state and course within an event and training seed."""
    running = sport == "running"
    study = "running" if running else "living"
    seed = portable.available(study, body)[block - 1]
    print(f"\n{body.title()} {sport} | {card.line} m | {card.cap} s limit | training seed {seed}")

    # Make the course once, outside the policy loop. Only Biped running used
    # the calibrated milder strength distribution. Extended races add a draw.
    if running:
        course = lengths.running(key, tier, body == "biped", None, None, card.repeats)
        for zone in courses.sections(course, card.line):
            print(f"  {zone.start:.1f}–{zone.end:.1f} m: {LAWS[zone.law]} × {zone.strength:.2f}")
    else:
        course = lengths.hurdles(key, body, tier, False, None, None, card.repeats)
        print("  Bars (position / height): " + ", ".join(f"{x:.2f} m / {h} cm" for x, h in course))

    start = None
    for role, label in (RUNNERS if running else HURDLERS).items():
        # The manifest binds the weights and their native observation recipe.
        file = portable.load(study, body, seed, role)
        policy = actor(file.path)
        record = dict(body=body, group="tier1", view="", recipe=file.cfg,
                      schema="tier1" if running else "legacy")
        if running:
            result = sim.run(record, policy, key, course, card.line, card.cap)
        else:
            result = sim.jump(record, policy, key, course, card.cap,
                              line=card.line, native_sensors=True)

        identity = (result["start"], result["physics"])
        if start is not None and start != identity:
            raise RuntimeError("Initial state or physics changed between competitors")
        start = identity
        if result["finish"]:
            seconds = result["time"]
            outcome = f"finish in {seconds:.3f} s ({card.line / seconds:.2f} m/s)"
        else:
            outcome = f"{result['failure']} at {result['metres']:.2f} m"
        if not running:
            outcome += f" | {result['prefix']}/{len(course)} consecutive clearances"
        print(f"  {label:12} {file.digest[:10]}  {outcome}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", choices=("cat", "biped"))
    parser.add_argument("--sport", choices=("running", "hurdles"))
    parser.add_argument("--course", choices=EXHIBITIONS, default="ordinary")
    parser.add_argument("--extended", action="store_true", help="Double the race distance")
    parser.add_argument("--block", type=int, choices=(1, 2, 3), default=1,
                        help="Matched Tier 1 training block within each event")
    args = parser.parse_args()

    key, tier = EXHIBITIONS[args.course]
    events = lengths.EXTENDED if args.extended else lengths.PRIMARY
    print(f"Exhibition only | {tier} | scenario {key} | weight identifiers are SHA-256 prefixes")
    for (body, sport), card in events.items():
        if (args.body is None or args.body == body) and (args.sport is None or args.sport == sport):
            race(body, sport, card, key, tier, args.block)


if __name__ == "__main__":
    main()
