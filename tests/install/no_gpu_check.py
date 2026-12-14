# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""An installed hybridizer on a machine with no GPU: it imports, it
transcodes, it says why each GPU backend cannot run here, and init() still
refuses -- the python backend is usable, and is never chosen for you, so the
refusal says it exists -- and a kernel runs on the python backend when it is
asked for.

    python tests/install/no_gpu_check.py

Run by the release workflow against the wheel, from outside the repository,
so that it is the installed package being tested and not the source tree.
Exit code 1 if any of these does not hold.
"""

import os
import sys

import numpy

import hybridizer
from hybridizer import threadIdx


def kernel(n: int, out):
    i = threadIdx.x
    if i < n:
        out[i] = 2.0 * i


def main():
    failed = []
    # What init() does when nothing is asked for is the point.
    os.environ.pop("HYBRIDIZER_BACKEND", None)
    print("hybridizer from", hybridizer.__file__)

    hc = hybridizer.processfunction(kernel)
    if "__global__" not in hc["source"]:
        failed.append("processfunction returned no kernel")
    print("transcoded:", len(hc["source"]), "characters of", hc["target"])

    listed = hybridizer.backends()
    for name, usable, detail in listed:
        print("backend %-6s usable=%s  %s" % (name, usable, detail))
        if name == "python":
            # The interpreter, which every machine has.
            if not usable:
                failed.append("the python backend claims not to be usable")
        elif usable:
            failed.append("%s claims to be usable on a machine with no GPU" % name)
        elif not detail:
            failed.append("%s is unusable and does not say why" % name)
    if len(listed) < 2:
        failed.append("backends() lists %d backend(s)" % len(listed))
    if not listed or listed[-1][0] != "python":
        failed.append("backends() does not list the python backend last")

    try:
        hybridizer.init()
        failed.append("init() succeeded with no GPU")
    except RuntimeError as exc:
        print("init() refused:", str(exc).splitlines()[0])
        if 'init("python")' not in str(exc):
            failed.append("init()'s refusal does not say that init(\"python\") exists")

    # Device memory needs a backend, and its absence is an exception -- asked
    # before init("python"), after which the python backend would answer.
    # numpy is imported at the top, which the python backend's run needs too.
    try:
        hybridizer.device_array(numpy.zeros(4))
        failed.append("device_array() succeeded with no GPU")
    except RuntimeError as exc:
        print("device_array() refused:", str(exc).splitlines()[0])

    try:
        hybridizer.device_empty(4)
        failed.append("device_empty() succeeded with no GPU")
    except RuntimeError as exc:
        print("device_empty() refused:", str(exc).splitlines()[0])

    if hybridizer.init("python") != "python":
        failed.append("init(\"python\") did not choose the python backend")
    out = numpy.zeros(8)
    hybridizer.launch(hybridizer.compile(hybridizer.processfunction(kernel)),
                      1, 1, 1, 8, 1, 1, 0, 0, 8, out)
    if list(out) != [2.0 * i for i in range(8)]:
        failed.append("the python backend computed %s" % list(out))
    else:
        print("ran on the python backend:", [float(v) for v in out])

    for f in failed:
        print("FAILED:", f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
