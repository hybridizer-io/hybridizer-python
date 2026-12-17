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
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, shared_memory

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


# The CPU side of a comparison: NumPy in worker processes, on arrays they all
# share. Processes rather than threads, which Python's lock holds back on this
# kind of work. How many processes and how large a slice is fastest depends on
# the machine and on the work, so the samples measure it and compare the GPU
# with the fastest setup found. Starting the processes is left out of timings.

def cpu_count():
    # Windows allows a pool 61 processes.
    return min(61, getattr(os, "process_cpu_count", os.cpu_count)() or 1)


def shared_memory_fits(nbytes):
    """False where shared memory is too small for `nbytes`: a Docker container
    has 64 MB of /dev/shm unless run with --shm-size."""
    return not os.path.isdir("/dev/shm") or shutil.disk_usage("/dev/shm").free > nbytes


_blocks, _arrays = [], []      # what a worker process holds


def _attach(specs):
    import numpy
    for name, shape, dtype in specs:
        _blocks.append(shared_memory.SharedMemory(name=name))
        _arrays.append(numpy.ndarray(shape, dtype, buffer=_blocks[-1].buf))


def _run(func, part, args):
    func(_arrays, part, *args)


class CpuPool(object):
    """`workers` processes, and the arrays they share with this one, given as
    (shape, dtype) and found in .arrays. Tasks are module-level functions,
    called as func(arrays, part, *args)."""

    def __init__(self, workers, *shapes):
        import numpy
        self.workers, self.arrays, self._blocks, specs = workers, [], [], []
        for shape, dtype in shapes:
            nbytes = int(numpy.prod(shape)) * numpy.dtype(dtype).itemsize
            block = shared_memory.SharedMemory(create=True, size=nbytes)
            self._blocks.append(block)
            self.arrays.append(numpy.ndarray(shape, dtype, buffer=block.buf))
            specs.append((block.name, shape, dtype))
        self._pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                         initializer=_attach, initargs=(specs,))

    def map(self, func, count, size, *args):
        """func on slices of `size` covering range(count)."""
        parts = [slice(a, min(a + size, count)) for a in range(0, count, size)]
        list(self._pool.map(_run, [func] * len(parts), parts, [args] * len(parts)))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._pool.shutdown()
        self.arrays = []          # views must go before their blocks close
        for block in self._blocks:
            block.close()
            block.unlink()


def tune(open_pool, measure, count, sizes, workers=None, repeats=2):
    """The fastest CPU setup. open_pool(n) answers a CpuPool of n processes;
    measure(pool, size) runs the work and answers a tuple of seconds, one per
    phase. Answers the number of processes and the slice size of each phase.
    `workers` fixes the number of processes."""
    cores = cpu_count()
    counts = [workers] if workers else sorted({1, max(1, cores // 3),
                                               max(1, 2 * cores // 3), cores})
    sizes = sorted({min(s, count) for s in sizes})
    best = None
    for n in counts:
        with open_pool(n) as pool:
            measure(pool, sizes[-1])      # starts the processes
            runs = {s: [measure(pool, s) for _ in range(repeats)] for s in sizes}
        phases = range(len(runs[sizes[0]][0]))
        fastest = [min(sizes, key=lambda s: min(r[i] for r in runs[s])) for i in phases]
        total = sum(min(r[i] for r in runs[fastest[i]]) for i in phases)
        if best is None or total < best[0]:
            best = total, n, fastest
    return best[1], best[2]


class Kernel(object):
    """A Python function transcoded for the GPU and compiled.

        k = Kernel(saxpy)
        k.launch(grid=(64, 1), block=(128, 1), args=(n, a, x, y))

    Compilation happens once, in the constructor. numpy arrays passed to
    launch are mapped to the device and written back when the kernel returns,
    so results are read straight from the arrays afterwards; arrays="copy"
    copies them to the GPU and back instead. A hybridizer.device_array is
    used where it is, in either mode.
    """

    def __init__(self, func):
        init()
        hc = hybridizer.processfunction(func)
        self.source = hc["source"]
        self._hc = hybridizer.compile(hc)
        self.name = func.__name__

    def launch(self, grid, block, args, shared_bytes=0, arrays="map"):
        gx, gy = grid
        bx, by = block
        start = time.perf_counter()
        self._hc = hybridizer.launch(self._hc, gx, gy, 1, bx, by, 1,
                                     shared_bytes, 0, *args, arrays=arrays)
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
        name = kernel.name if isinstance(kernel, Kernel) else kernel.__name__
        backend = _backend or next(row[0] for row in hybridizer.devices() if row[5])
        print("\n----- %s source generated for %s -----" % (backend, name))
        print(kernel.source)
