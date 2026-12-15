"""Record the runtime dependencies and verify every vendored source by its upstream blob ID."""
import hashlib
import importlib.metadata as packages
import json
import platform
import shutil
import subprocess
import sys
from protocol import ROOT

def check_vendor():
    files=(ROOT/"vendor/SOURCES").read_text().strip().splitlines()
    for line in files:
        expected,name=line.split(maxsplit=1)
        data=(ROOT/name).read_bytes()
        assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==expected,name
    return len(files)

if __name__=="__main__":
    import gymnasium as gym
    import stable_baselines3 as sb
    import cv2
    requested=["torch","numpy","mujoco","cloudpickle","typing-extensions","matplotlib","pillow",
               "imageio","packaging","absl-py","glfw","etils","pyopengl","scipy"]
    manifest=dict(python=platform.python_version(),platform=platform.platform(),cv=cv2.__version__,
                  gym=gym.__version__,sb3=sb.__version__,vendor_verified=check_vendor(),
                  packages={p:packages.version(p) for p in requested})
    for p in ("ffmpeg","ffprobe"):
        if shutil.which(p):
            manifest[p]=subprocess.check_output([p,"-version"]).decode().splitlines()[0]
    print(json.dumps(manifest,indent=2))
