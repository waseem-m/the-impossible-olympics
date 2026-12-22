"""Local control files, shared bulk data. Never relocate or adopt an existing run."""
import argparse
import os
from pathlib import Path
import re
import shutil

EXTRAS=Path(__file__).resolve().parent
MOUNT=Path("/mnt/shared")
GIB=1<<30
DEVICE="Project_in_RL"
_RESERVED=re.compile(r"(?i)^(aux|con|nul|prn|com[1-9]|lpt[1-9])(\..*)?$")


def safe_relative(name):
    path=Path(name)
    if not path.parts or path.is_absolute() or any(
            part in (".","..") or part.endswith((" ",".")) or _RESERVED.match(part) or
            re.search(r'[\\:*?"<>|\x00-\x1f]',part) or len(part.encode("utf-16-le"))>510
            for part in path.parts):
        raise ValueError(f"Invalid portable data path {path}")
    return path


def workspace():
    if os.getenv("OLYMPICS_WORKSPACE"):
        return Path(os.environ["OLYMPICS_WORKSPACE"]).resolve()
    return next((p for p in EXTRAS.parents if p.name==DEVICE),EXTRAS.parent)


def locations():
    local=workspace()
    mode=os.environ.get("OLYMPICS_STORAGE","auto")
    if mode not in ("auto","shared","local"):
        raise ValueError("OLYMPICS_STORAGE must be auto, shared or local")
    custom=os.environ.get("OLYMPICS_SHARED_ROOT")
    if mode=="local" or (mode=="auto" and not custom and local.name!=DEVICE):
        return local,None
    if not custom and not MOUNT.is_mount():
        raise OSError("Mount /mnt/shared before writing research artifacts")
    dest=Path(custom) if custom else MOUNT/DEVICE
    if not dest.is_absolute() or not dest.is_dir() or dest.resolve()!=dest:
        raise OSError("Use an existing, absolute shared root without symbolic links")
    if dest==local or local in dest.parents or dest in local.parents:
        raise ValueError("Shared and local workspaces must be disjoint")
    if dest.stat().st_uid!=os.getuid() or dest.stat().st_mode&0o077:
        raise PermissionError("Use an owner-private shared project directory")
    return local,dest


def capacity(root,expected=0):
    floor=int(os.environ.get("OLYMPICS_RESERVE_GIB","40"))
    if expected<0 or floor<0:
        raise ValueError("Negative space requirement")
    if shutil.disk_usage(root).free<expected+floor*GIB:
        raise OSError(f"Insufficient space above {floor} GiB reserve")


def bind(path,*,expected=0):
    """Provision an empty directory for new large outputs. Return its Linux name.

    Only put immutable data here. Create child runs exclusively. A configuration
    or mount mismatch must never cause a split run or overwrite existing files.
    """
    local,dest=locations()
    path=Path(os.path.abspath(path))
    relative=safe_relative(path.relative_to(local))
    if path.parent.resolve()!=path.parent:
        raise OSError("Refusing to traverse a link in the local parent path")
    if dest is None:
        if path.is_symlink():
            raise OSError("Cannot treat an existing shared link as a local directory")
        path.mkdir(parents=True,exist_ok=True)
        return path
    target=dest/relative
    if target.resolve()!=target:
        raise OSError("Shared parent path contains a link")
    capacity(dest,expected)
    if path.is_symlink():
        if path.readlink()!=target or not target.is_dir():
            raise OSError("Broken link or target mismatch")
        return path
    if path.exists() or target.exists():
        raise FileExistsError(f"Existing output tree requires a verified migration or relink: {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    target.mkdir(mode=0o700,parents=True,exist_ok=False)
    # Leave the empty destination intact for inspection on a racing creator.
    path.symlink_to(target,target_is_directory=True)
    if not os.path.samefile(path,target):
        raise OSError("Shared path verification failed")
    return path


def artifacts(*parts,expected=0):
    """Default path for large artifacts. No implicit creation of leaf run names."""
    suffix=safe_relative(Path(*parts)) if parts else Path()
    return bind(EXTRAS/"results/artifacts",expected=expected)/suffix


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gib",type=float,default=0.,help="Estimated additional primary output size")
    p.add_argument("components",nargs="*")
    args=p.parse_args()
    print(artifacts(*args.components,expected=int(GIB*args.gib)))
