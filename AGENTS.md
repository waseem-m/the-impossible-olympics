# Contributing to The Impossible Olympics

Use GitHub feature branches and pull requests for this project.

1. Check the working tree and the latest remote head. Start a new feature branch from an up-to-date `main`, or continue the existing branch for the same change.
2. Keep commits focused. Review the staged diff, including generated files. Keep credentials, machine paths, private data, environments and raw experiment archives out of commits.
3. Run the checks relevant to the change. The README lists the source, playback and simulation checks. Keep locked experiments and prior evidence intact. Label new exploratory results separately.
4. Push tested milestones to the feature branch. Verify the remote commit. If someone else has updated the branch, inspect and reconcile their changes without overwriting them.
5. Open a pull request into `main`. Describe what changed, tests run, results and limitations. Wait for the project owner's approval before merging. Verify the merged revision after an approved merge.

For new experiments, default large outputs to `archive_store.artifacts()` or `archive_store.bind()` as described in [storage guidance](extras/STORAGE.md). Keep live logs and working buffers local. Preserve path and mount checks and leave active runs untouched.
