# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""What every sample shares: finding hybridizer, compiling a kernel, checking.

Each sample is a plain script. Run it from anywhere:

    python 1.Simple/vector_add.py

hybridizer is used from wherever Python finds it: normally the package from
PyPI (`pip install -r requirements.txt`). In a checkout of the repository,
where these samples are developed, an in-place build of the tree they sit in
is used when nothing is installed.
"""

import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
# The Python sources of a checkout of the repository, if this is one.
_SOURCE_TREE = os.path.join(os.path.dirname(_HERE), "src")

try:
    import hybridizer  # noqa: F401
except ImportError as _not_installed:
    if not os.path.isfile(os.path.join(_SOURCE_TREE, "hybridizer", "__init__.py")):
        # The package is not there at all -- as opposed to there and failing
        # to load, which raises its own message about what is missing and is
        # let through untouched.
        if getattr(_not_installed, "name", None) == "hybridizer":
            sys.exit("hybridizer is not installed. From this directory:\n\n"
                     "    pip install -r requirements.txt\n\n"
                     "then run `python doctor.py` to check the GPU and driver.")
        raise
    # In a checkout of the repository: fall back to its in-place build.
    sys.path.insert(0, _SOURCE_TREE)
    import hybridizer  # noqa: F401


_backend = None

# The exit code of a sample that cannot run on this backend, which run_all
# counts apart from failures (77 is what automake and meson use for "skip").
SKIPPED = 77


def init():
    """Initialise the GPU once and answer the backend's name ("cuda", "hip",
    "metal", or "python" when HYBRIDIZER_BACKEND says so). Raises, saying
    why, if none can be used."""
    global _backend
    if _backend is None:
        _backend = hybridizer.init()
    return _backend


def size(n, python):
    """`n`, or `python` under the python backend, which runs a kernel in the
    interpreter, hundreds of times slower than a GPU: a size a GPU makes
    short work of can take it a quarter of an hour."""
    return python if init() == "python" else n


class Kernel(object):
    """A Python function transcoded for the GPU and compiled.

        k = Kernel(saxpy)
        k.launch(grid=(64, 1), block=(128, 1), args=(n, a, x, y))

    Compilation happens once, in the constructor. numpy arrays passed to
    launch are mapped to the device and written back when the kernel returns,
    so results are read straight from the arrays afterwards.
    """

    def __init__(self, func):
        init()
        hc = hybridizer.processfunction(func)
        self.source = hc["source"]
        self._hc = hybridizer.compile(hc)
        self.name = func.__name__

    def launch(self, grid, block, args, shared_bytes=0):
        gx, gy = grid
        bx, by = block
        start = time.perf_counter()
        self._hc = hybridizer.launch(self._hc, gx, gy, 1, bx, by, 1,
                                     shared_bytes, 0, *args)
        return time.perf_counter() - start


def report(name, ok, detail):
    """Print one result line and turn a failure into a non-zero exit code."""
    print("%-24s %s  %s" % (name, "ok    " if ok else "FAILED", detail))
    if not ok:
        sys.exit(1)


def skip(name, reason):
    """Say why this sample does not run on this backend, and stop."""
    print("%-24s skipped  on %s: %s" % (name, init(), reason))
    sys.exit(SKIPPED)


def show_source(kernel):
    """Print the source generated for this GPU -- CUDA, HIP or Metal -- when
    the sample is run with --source."""
    if "--source" in sys.argv:
        print("\n----- %s source generated for %s -----" % (init(), kernel.name))
        print(kernel.source)
