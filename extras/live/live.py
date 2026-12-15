"""Linux desktop launcher. Use ./play, or ./play --smoke on a headless computer."""

import argparse
import json
import os
import time
from pathlib import Path
from display import Screen
from meet import MODES, BASE, DURATIONS, TRAIN_SECONDS, REFERENCE
from track import preload
from hud import draw
from show import Show
from lineup import check_roster


def setup_screen():
    """Cap texture sampling at four workers. Keep inference and physics serial."""
    import cv2 as cv

    preload()
    # During offline movie production each worker retains a single OpenCV thread.
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    cv.setNumThreads(min(4, available))
    return cv.getNumThreads()


def handle(screen, show):
    dirty = False
    for ev in screen.events():
        dirty = True
        if ev[0] == "quit":
            show.quit = True
        elif ev[0] == "key":
            show.keypress(ev[1])
        elif ev[0] == "click":
            show.click(*ev[1:])
        elif ev[0] == "move":
            show.hover = ev[1:]
        elif ev[0] == "blur":
            if show.phase == "live":
                show.phase = "paused"
            elif show.phase == "count":
                show.phase = "ready"
    if show.fullscreen:
        screen.toggle()
        show.fullscreen = False
    return dirty


def desktop(screen, show):
    last = time.perf_counter()
    redraw = last
    while not show.quit:
        now = time.perf_counter()
        # Advance only to the present. Queued commands affect the next uncomputed action.
        if now - last > 1.0 and show.phase in ("count", "live"):
            show.phase = "paused" if show.phase == "live" else "ready"
        show.advance(now - last)
        last = now
        changed = handle(screen, show)
        if changed or (show.phase in ("count", "live") and not show.help) or now >= redraw:
            screen.show(draw(show))
            redraw = now + 0.25
        delay = 1 / 60 - (time.perf_counter() - now)
        if delay > 0:
            time.sleep(delay)


def smoke(screen, show, proof=False):
    # Exercise every screen, the actual SDL texture upload, the real clock, and replay.
    if proof:
        import cv2 as cv
        root = BASE.parent / "generated" / "display" / f"{show.seconds:g}-{show.key}"
        try:
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise SystemExit(f"Display evidence already exists in {root}. Use --smoke alone or a fresh copy.") from exc

    def frame(key):
        surface = draw(show)
        screen.show(surface)
        if proof:
            dest = folder / (key + ".jpg")
            assert surface.shape == (1080, 1920, 3)
            if not cv.imwrite(str(dest), surface, [cv.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(dest)

    for mode in MODES:
        if mode in ("Legs", "Partner") and show.seconds == REFERENCE:
            continue
        show.load(mode)
        if proof:
            folder = root / mode.replace(" ", "_")
            folder.mkdir(exist_ok=True)
            if show.heat.pilot:
                show.keypress("v")
                frame("alternate")
                show.keypress("v")
        frame("ready")
        show.click(1560, 232)
        assert show.phase == "count"
        show.advance(4.25)
        if show.heat.interactive:
            show.keypress("1")
            show.keypress("k")
        show.advance(4.7)
        frame("running")
        show.advance(show.seconds)
        assert show.phase == "end"
        frame("finish")
        if proof:
            recorded = json.dumps(show.latest, allow_nan=False, indent=1)
            (folder / "race.json").write_text(recorded, encoding="utf8")
        show.keypress("r")
        show.advance(3 + show.seconds)
        assert show.phase == "end" and show.reference and not show.warning
        print(mode, "OK", flush=True)
    print("SDL2 headless run passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, default="Shuffle")
    p.add_argument("--duration", type=float, choices=DURATIONS,
                   help="Seconds of simulation, excluding countdown (default 20, replays use saved duration)")
    p.add_argument("--seed", type=int, help="Exhibition number from 0 to 99999999")
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Run the SDL2 dummy-display checks and exit")
    p.add_argument("--proof", action="store_true", help="Save diagnostic frames and race inputs during --smoke")
    p.add_argument("--replay", type=Path, help="Re-simulate one saved heat")
    p.add_argument("--original", action="store_true", help="Use the alternate view for Swimmer or Biped (V). In the new Biped event this shows training progress.")
    args = p.parse_args()
    if args.proof and not args.smoke:
        p.error("--proof needs --smoke")
    if args.replay and args.smoke:
        p.error("Use --replay in the desktop app. The --smoke test runs its own scripts.")
    if not args.replay and args.mode in ("Legs", "Partner") and args.duration == REFERENCE:
        p.error(f"{args.mode} supports 20, 40, 60, 80 and 100 seconds.")
    if args.mode == "Partner" and args.original:
        p.error("Use V in Partner to compare the selected and last checkpoints.")
    if args.mode == "Legs" and args.original:
        p.error("Use V in Legs to switch between comparison and training views.")
    try:
        if not check_roster():
            print("Source-only build. Final weights absent. Using the archived development athletes.", flush=True)
    except (OSError, ValueError, TypeError, KeyError) as error:
        p.error(f"Incomplete athlete export. Check live/roster or extract the full research archive. {error}")
    if args.smoke:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    if args.seed is not None and not 0 <= args.seed <= 99999999:
        p.error("Use a race number from 0 to 99999999")
    try:
        replay = json.loads(args.replay.read_text()) if args.replay else None
        seconds = args.duration or TRAIN_SECONDS
        if args.replay:
            args.seed = replay["plan"]["key"]
            seconds = replay["plan"].get("seconds", REFERENCE)
            if args.duration is not None and seconds != args.duration:
                raise ValueError("Requested duration conflicts with this recording")
        show = Show(args.mode, args.seed, logs=None if args.smoke else BASE / "logs",
                    replay=replay, seconds=seconds)
    except (OSError, ValueError, TypeError, KeyError) as error:
        if not args.replay:
            raise
        p.error(f"Cannot load replay {args.replay} ({error})")
    if args.original and show.heat.pilot and not replay:
        show.keypress("v")
    try:
        try:
            screen = Screen(args.fullscreen)
        except (OSError, RuntimeError) as error:
            p.error(f"SDL display unavailable ({error}). Launch from a graphical Linux session.")
        try:
            if not args.smoke and screen.driver in ("dummy", "offscreen"):
                p.error(f"SDL selected {screen.driver}. No visible window is available. "
                        "Run bash play from a graphical desktop or use --smoke for tests.")
            setup_screen()
            screen.show(draw(show))
            if args.smoke:
                smoke(screen, show, args.proof)
            else:
                desktop(screen, show)
        finally:
            screen.close()
    finally:
        show.close()


if __name__ == "__main__":
    main()
