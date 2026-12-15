# Reproducing the 80 m development study

Run from extras on a new checkout. Follow [environment setup](../REPRODUCE.md), including FFmpeg for video. The repository contains the original frozen starting policies in sprint80/weights. No older training directory or competition bank is required. Scripts create fresh files under results/s80, and several intentionally refuse to replace existing evidence. Use a fresh worktree for reruns. Keep assertions enabled. Training used CPU, single-threaded per worker. Reduce the worker counts if necessary.

For just the interactive explorer, run `python3 sprint80/board.py sprint80/data` and open sprint80/data/scoreboard.html locally. The 700-row matrix stores centiseconds, with empty cells for disqualification. Each column after key and family is one fixed policy and sensor condition. Summary rows are per policy and family plus pooled rows. Scores are fractions. strict_geometry rescores both lanes treating every uncertain or overlapping interpolation as a failure. Comparisons to the same runner count a legal tie as shared first.

```bash
./run -m sprint80.bench pilot
./run -m sprint80.bench pool --start 251000 --n 96 --pool seven varied pace gauge
./run -m sprint80.audit pilot 4
./run -m sprint80.probes
./run -m sprint80.learn screen
./run -m sprint80.evaluate screen 252000 40 32
./run -m sprint80.learn tune --arms safe middle fast win --lr 0.00003 --std .014 --workers 8
./run -m sprint80.evaluate tune 252000 40 32 --workers 10
./run -m sprint80.analysis pilot screen-32 tune-32
sha256sum sprint80/DESIGN.md > results/s80/plan.sha256
./run -m sprint80.learn confirm --neutral --paired --arms safe fast win --seeds 701 702 703 704 705 706 707 708 --lr .00003 --rounds 64 --workers 16
./run -m sprint80.evaluate confirm 254000 100 64 --workers 16
./run -m sprint80.transfer
./run -m sprint80.spring
./run -m sprint80.spring --short
sha256sum -c results/s80/plan.sha256
./run -m sprint80.verify
./run -m sprint80.report
./run -m sprint80.board results/s80
./run -m unittest sprint80.test_race sprint80.test_report
./run -m unittest discover -s tests
./live/run -m sprint80.broadcast
./live/run -m sprint80.closeup
```

The two movie entry points replay the documented cases. The race clip expects three legal finishes and checks the interpolated paths. The close-up reads the probe log. The broadcast uses case-specific graphics. Compare ticks, hashes and scores before reusing them on another system. Numeric library and hardware differences may change the optimization path. Film JSON includes the input identifiers and master hashes. The 720p copies preserve the 50 fps frame count and audio stream. Use the local 1080p masters for projection.
