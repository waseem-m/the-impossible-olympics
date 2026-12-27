"""After campaign close, serve custom exhibitions without starting any research."""

import concurrent.futures
import fcntl
import subprocess
import time

from . import store as s


def permitted():
    until = s.LOCAL / "enabled"
    if not until.exists() or time.time() < float(until.read_text()):
        return False
    if not (s.HOME / "rl-distill-hpo-local/capacity/sd-finished").exists():
        return False
    for unit in ("hpo", "depth", "matrix"):
        if (
            subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", f"impossible-olympics-{unit}.service"]
            ).returncode
            != 3
        ):
            return False
    return s.safe()


def score():
    from .scoring import consume

    return consume(custom_only=True)


def main():
    with (s.LOCAL / "after.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
            while True:
                with s.db() as con:
                    n = con.execute("""SELECT count(*) FROM jobs WHERE status IN ('pending','busy')
                                  AND EXISTS (SELECT 1 FROM refs WHERE job=jobs.id AND name LIKE 'custom-%')""").fetchone()[
                        0
                    ]
                if n and permitted():
                    futures = [pool.submit(score) for _ in range(min(4, n))]
                    for future in futures:
                        future.result()
                else:
                    time.sleep(5 if permitted_time() else 180)


def permitted_time():
    f = s.LOCAL / "enabled"
    return f.exists() and time.time() >= float(f.read_text())


if __name__ == "__main__":
    main()
