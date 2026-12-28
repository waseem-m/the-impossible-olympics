"""Installed only after protected closure. No generic startup path, even on rollback."""
from pathlib import Path
import sys


def main():
    module = Path(__file__).resolve()
    # Append, preserving the legacy run script's registered module search order.
    # An absolute script invocation otherwise shadows the simulator's core/arena.py.
    if sys.path and Path(sys.path[0]).resolve()==Path(__file__).resolve().parent:
        sys.path.pop(0)
    sys.path.append(str(module.parents[1]))
    from presentation_evidence.dispatch import serve
    serve(module.parents[3])


if __name__ == "__main__":
    main()
