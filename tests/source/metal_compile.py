# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Compile the generated Metal source of every recorded kernel as MSL 3.2.

    python tests/source/metal_compile.py [--jobs N]

tests/source/golden/metal holds the source the transcoder writes for each kernel of
the tests and samples that Metal does not refuse. This compiles each of them,
with the runtime headers, by Xcode's offline Metal compiler, in the language
of macOS 15 (MSL 3.2), the oldest system the package supports: MSL 3.2 wants
an address space on every pointer and reference that MSL 4 infers, so a
kernel can compile on a newer Mac and not on macOS 15. Nothing runs, so no
GPU is needed -- only the Metal toolchain, which comes with Xcode 16 (Xcode
26: `xcodebuild -downloadComponent MetalToolchain`).

The flags follow the backend's MTLCompileOptions (native/backends/metal): language
3.2, no fast math. Exit code: the number of kernels that do not compile.
"""

import argparse
import concurrent.futures
import glob
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# Kernels whose Metal source is meant not to compile, and why.
EXPECTED = {
    "coverage/an-intrinsic-with-no-spelling-for-cuda.metal":
        "the case gives Metal a spelling that names a stub which does not exist",
}
FLAGS = ["-std=metal3.2", "-mmacosx-version-min=15.0", "-fno-fast-math",
         "-I", os.path.join(ROOT, "src", "hybridizer", "include"), "-x", "metal"]


def compile_one(path, out_dir):
    out = os.path.join(out_dir, os.path.basename(os.path.dirname(path)) + "-" +
                       os.path.basename(path) + ".air")
    proc = subprocess.run(["xcrun", "-sdk", "macosx", "metal"] + FLAGS + ["-c", path, "-o", out],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return path, proc.returncode, proc.stdout.decode("utf-8", "replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args()

    version = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    first = version.stdout.decode("utf-8", "replace").strip().splitlines()
    print(first[0] if first else "metal --version said nothing")
    if version.returncode != 0:
        return 1

    kernels = sorted(glob.glob(os.path.join(HERE, "golden", "metal", "*", "*.metal")))
    failed, refused = [], 0
    with tempfile.TemporaryDirectory() as out_dir, \
            concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for path, code, log in pool.map(lambda p: compile_one(p, out_dir), kernels):
            name = os.path.relpath(path, os.path.join(HERE, "golden", "metal"))
            why = EXPECTED.get(name)
            if code != 0 and why is not None:
                refused += 1
                print("refused, as expected  %s: %s" % (name, why))
            elif code != 0:
                failed.append(name)
                print("FAILED  %s" % name)
                # The errors only: the headers' warnings would bury them.
                lines = log.strip().splitlines()
                for i, l in enumerate(lines):
                    if "error:" in l:
                        print("\n".join("    " + x for x in lines[i:i + 3]))
            elif why is not None:
                failed.append(name)
                print("FAILED  %s compiles, and is recorded as refused: %s" % (name, why))
    print()
    print("%d of %d kernels compile as MSL 3.2%s" % (
        len(kernels) - len(failed) - refused, len(kernels),
        ", %d refused as expected" % refused if refused else ""))
    return len(failed)


if __name__ == "__main__":
    sys.exit(main())
