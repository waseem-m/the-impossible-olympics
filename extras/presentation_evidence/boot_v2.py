"""Explicit service override. An uncommitted installation runs the original command."""
import os
from pathlib import Path
import sys


def main():
    module = Path(__file__).resolve()
    workspace = module.parents[3]
    saved = workspace/"rl-presentation-local/execution-v2"
    if not any(os.path.lexists(saved/p) for p in ("suspended.json","committed")):
        program = workspace/"rl-correction/extras/correction/backfill.py"
        os.execv(sys.executable,[sys.executable,str(program),"--local",str(workspace/"rl-hpo-local"),
                                "--workers","21"])
    # Even if the private registration or control file is damaged, never fall
    # through to the generic runner after the commit.
    sys.path.append(str(module.parents[1]))
    from presentation_evidence.dispatch import serve
    serve(workspace)


if __name__ == "__main__":
    main()
