# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Run every sample and report which passed.

    python run_all.py

Each sample is run in its own process, so one that crashes the GPU context
does not take the others with it. A sample that cannot run on this backend
says why and is counted as skipped, not failed. Exit code is the number of
failures.
"""

import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SKIPPED = 77   # common.SKIPPED, not imported: run_all needs no GPU to start


def main():
    samples = sorted(glob.glob(os.path.join(HERE, "[0-9]*", "*.py")))
    # Redirected Python output uses the locale encoding on some systems.
    sample_env = dict(os.environ, PYTHONIOENCODING="utf-8")
    failed, skipped = [], []
    for path in samples:
        name = os.path.relpath(path, HERE)
        proc = subprocess.run([sys.executable, path], cwd=HERE, env=sample_env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace")
        out = proc.stdout.strip()
        last = out.splitlines()[-1] if out else ""
        if proc.returncode in (0, SKIPPED):
            print("%-32s %s" % (name, last))
            if proc.returncode == SKIPPED:
                skipped.append(name)
        else:
            failed.append(name)
            print("%-32s FAILED (exit %d)" % (name, proc.returncode))
            print("\n".join("    " + l for l in out.splitlines()[-15:]))
    print()
    ran = len(samples) - len(skipped)
    print("%d of %d samples passed%s" % (
        ran - len(failed), ran,
        ", %d skipped on this backend" % len(skipped) if skipped else ""))
    return len(failed)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
