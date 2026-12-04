"""Run every sample and report which passed.

    python run_all.py

Each sample is run in its own process, so one that crashes the CUDA context
does not take the others with it. Exit code is the number of failures.
"""

import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    samples = sorted(glob.glob(os.path.join(HERE, "[0-9]*", "*.py")))
    failed = []
    for path in samples:
        name = os.path.relpath(path, HERE)
        proc = subprocess.run([sys.executable, path], cwd=HERE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = proc.stdout.decode("utf-8", "replace").strip()
        last = out.splitlines()[-1] if out else ""
        if proc.returncode == 0:
            print("%-32s %s" % (name, last))
        else:
            failed.append(name)
            print("%-32s FAILED (exit %d)" % (name, proc.returncode))
            print("\n".join("    " + l for l in out.splitlines()[-15:]))
    print()
    print("%d of %d samples passed" % (len(samples) - len(failed), len(samples)))
    return len(failed)


if __name__ == "__main__":
    sys.exit(main())
