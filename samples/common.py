"""What every sample shares: finding hybridcuda, compiling a kernel, checking.

Each sample is a plain script. Run it from anywhere:

    python 1.Simple/vector_add.py

hybridcuda is used from wherever Python finds it: normally the package from
PyPI (`pip install -r requirements.txt`). In a checkout of the repository,
where these samples are developed, an in-place build of the tree they sit in
is used when nothing is installed.
"""

import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOURCE_TREE = os.path.dirname(_HERE)

try:
    import hybridcuda  # noqa: F401
except ImportError as _not_installed:
    if not os.path.isfile(os.path.join(_SOURCE_TREE, "hybridcuda", "__init__.py")):
        # The package is not there at all -- as opposed to there and failing
        # to load, which raises its own message about the driver or NVRTC
        # and is let through untouched.
        if getattr(_not_installed, "name", None) == "hybridcuda":
            sys.exit("hybridcuda is not installed. From this directory:\n\n"
                     "    pip install -r requirements.txt\n\n"
                     "then run `python doctor.py` to check the GPU and driver.")
        raise
    # In a checkout of the repository: fall back to its in-place build.
    sys.path.insert(0, _SOURCE_TREE)
    import hybridcuda  # noqa: F401


_initialised = False


def init():
    """Create the CUDA context once. Raises if there is no usable device."""
    global _initialised
    if not _initialised:
        status = hybridcuda.initcuda()
        if status != 0:
            raise RuntimeError("initcuda failed with CUresult %d" % status)
        _initialised = True


class Kernel(object):
    """A Python function transcoded to CUDA, JIT-compiled and linked.

        k = Kernel(saxpy)
        k.launch(grid=(64, 1), block=(128, 1), args=(n, a, x, y))

    Compilation happens once, in the constructor. numpy arrays passed to
    launch are mapped to the device and written back when the kernel returns,
    so results are read straight from the arrays afterwards.
    """

    def __init__(self, func):
        init()
        hc = hybridcuda.processfunction(func)
        self.cuda_source = hc["cuda"]
        hc = hybridcuda.cudajitcode(hc)
        hc = hybridcuda.ptxlinkcode(hc)
        self._hc = hc
        self.name = func.__name__

    def launch(self, grid, block, args, shared_bytes=0):
        gx, gy = grid
        bx, by = block
        start = time.perf_counter()
        self._hc = hybridcuda.launch(self._hc, gx, gy, 1, bx, by, 1,
                                     shared_bytes, 0, *args)
        return time.perf_counter() - start


def report(name, ok, detail):
    """Print one result line and turn a failure into a non-zero exit code."""
    print("%-24s %s  %s" % (name, "ok    " if ok else "FAILED", detail))
    if not ok:
        sys.exit(1)


def show_cuda(kernel):
    """Print the generated CUDA when the sample is run with --cuda."""
    if "--cuda" in sys.argv:
        print("\n----- generated CUDA for %s -----" % kernel.name)
        print(kernel.cuda_source)
