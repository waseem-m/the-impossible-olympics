# Large outputs

On the lab workspace named `Project_in_RL`, new studies use the mounted volume under `/mnt/shared/Project_in_RL`. The path relative to the workspace is the same on both sides. The link lives on Linux. On a fresh machine, create a private shared project directory owned by the current researcher, mode 0700. Verify the mount first. Other workspaces use local storage by default.

From `extras/` use `./run -m archive_store --gib 2 study/run-01` to print the path for a new run with two GiB of planned artifacts. The helper provisions only the parent storage area. In Python use

```python
from archive_store import GIB, artifacts
from pathlib import Path

out = artifacts("study/run-01", expected=2*GIB)
out.mkdir(parents=True, exist_ok=False)
log = Path("results/study/run-01")
log.mkdir(parents=True, exist_ok=False)
```

Write checkpoints, large datasets, compressed trial rows, videos and final archives to `out`. Put progress, live buffers, locks and repeatedly updated small files in `log`. Keep code, environments and executable launchers on Linux. When an existing reproducible command expects a particular new folder, `bind(Path("results/study/large"))` provisions exactly that path instead. Use a fresh run ID. Neither API relocates an existing directory.

Set `OLYMPICS_STORAGE=local` for a new local-only study, or `shared` to require a mounted destination. `OLYMPICS_WORKSPACE` can specify the local workspace and `OLYMPICS_SHARED_ROOT` a dedicated existing shared mirror on another machine. Default capacity checks leave 40 GiB free. Coordinate other projects' allocations separately and raise `OLYMPICS_RESERVE_GIB` for overlapping work. Calls fail on a missing mount, unexpected link, pre-existing destination, unsafe path or insufficient space.

Use regular files and Windows-compatible case-distinct names (avoid names differing only by letter case). Keep Linux metadata and SHA-256 records with the run. Make portable packages with dereferenced data and verify their contents. A Linux symbolic link depends on the mounted SSD. This arrangement frees partition space and does not provide a second physical backup. Existing locked studies keep their original output behavior.
