# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""An installed hybridizer on a machine with no GPU: it imports, it
transcodes, and it says why each backend cannot run here.

    python tests/install/no_gpu_check.py

Run by the release workflow against the wheel, from outside the repository,
so that it is the installed package being tested and not the source tree.
Exit code 1 if any of the three does not hold.
"""

import sys

import hybridizer
from hybridizer import threadIdx


def kernel(n: int, out):
    i = threadIdx.x
    if i < n:
        out[i] = 2.0 * i


def main():
    failed = []
    print("hybridizer from", hybridizer.__file__)

    hc = hybridizer.processfunction(kernel)
    if "__global__" not in hc["source"]:
        failed.append("processfunction returned no kernel")
    print("transcoded:", len(hc["source"]), "characters of", hc["target"])

    listed = hybridizer.backends()
    for name, usable, detail in listed:
        print("backend %-6s usable=%s  %s" % (name, usable, detail))
        if usable:
            failed.append("%s claims to be usable on a machine with no GPU" % name)
        elif not detail:
            failed.append("%s is unusable and does not say why" % name)
    if not listed:
        failed.append("backends() lists nothing")

    try:
        hybridizer.init()
        failed.append("init() succeeded with no GPU")
    except RuntimeError as exc:
        print("init() refused:", str(exc).splitlines()[0])

    # Device memory needs a backend, and its absence is an exception.
    try:
        import numpy
    except ImportError:
        numpy = None
    if numpy is not None:
        try:
            hybridizer.device_array(numpy.zeros(4))
            failed.append("device_array() succeeded with no GPU")
        except RuntimeError as exc:
            print("device_array() refused:", str(exc).splitlines()[0])

    for f in failed:
        print("FAILED:", f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
