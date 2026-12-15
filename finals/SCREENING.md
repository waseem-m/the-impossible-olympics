# Run the original Olympics offline

Open [the interactive show](classroom/index.html) after extracting the whole checkout. Select **Race only** for the five-event competition or **Start the show** for the RL project. Both include the audience choice of Medley order. Use **Chapters** for the ghost race, controller swaps, alternative rewards and comparison of four course methods.

| Key | Action |
| --- | --- |
| Space | Play or pause a film |
| Left and right arrows | Go back or advance |
| 1–4 | Register a prediction during a vote |
| N | Open speaker notes |
| C | Show all chapters |
| F | Full screen |
| Home | Return to the opening |

[Presenter guide](classroom/Presenter.pdf) · [Timed script](classroom/SPEAKER.md) · [All 14 chapter films](stadium/video/) · [Published figures](generated/figures/index.html) · [Specialist field lab](../demo/index.html)

These are 1280 × 720 screening copies of the original 1920 × 1080 classroom films. They keep every frame at 50 fps. The audio packets are unchanged. The [manifest](stadium/video/screening.json) gives the checksums, exact durations, sizes and frame counts. The desktop classroom pack still has the full-resolution films, continuous cuts, Live gallery and extra material. The original source templates **START_HERE.html** and **classroom/check.html** expect that complete pack. For this checkout use **classroom/index.html**.

For an independent check of the offline show, run `node finals/tools/chapters.cjs` from the repository root. It exercises the chapter transitions, both final votes, the interactive practice schedule and the PPO ratio controls using DOM test doubles. To confirm actual media decoding, run `python3 extras/tools/source_edition.py --verify --media` with FFmpeg installed. Always check the picture and sound in your classroom browser.

The extension remains a separate development exhibition. All its examples and training comparisons use other protocols. See the [project guide](../README.md) to launch the desktop app.
