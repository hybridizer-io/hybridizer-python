# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""What only the python backend has: its schedules, its strictness, and the
device semantics it has to give the intrinsics on the host.

    PYTHONPATH=src python tests/python/python_backend.py

The kernels run in the interpreter (hybridizer.python), so this needs the
built extension and no GPU. Where a GPU is usable too, the kernel dict is
also taken from it to the python backend and back. tests/gpu/coverage.py,
gpu_endtoend.py and auto_backend.py run under this backend as well, with
HYBRIDIZER_BACKEND=python; this file is what they cannot say.

Exit code: the number of checks that failed.
"""

import faulthandler
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import traceback
import warnings

import numpy
from numpy.typing import NDArray

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import hybridizer  # noqa: E402
import hybridizer.python as hp  # noqa: E402
from hybridizer import (In, Out, atomic_add, blockDim, blockIdx, gridDim,  # noqa: E402
                        shared, syncthreads, threadIdx)
from hybridizer import _interpreter  # noqa: E402

FAILURES = []
CHECKS = []


def check(name):
    def wrap(fn):
        CHECKS.append((name, fn))
        return fn
    return wrap


def launch(hc, grid, block, *args, **kwargs):
    return hybridizer.launch(hc, grid[0], grid[1], 1, block[0], block[1], 1, 0, 0, *args, **kwargs)


def kernel(fn):
    return hybridizer.compile(hybridizer.processfunction(fn))


def gpu():
    """A GPU backend this machine can use, or None."""
    for name, usable, _ in hybridizer.backends():
        if usable and name != "python":
            return name
    return None


# ---------------------------------------------------------------------------
# the kernels
# ---------------------------------------------------------------------------


def claim_order(log, counter):
    # Each thread takes the next slot and writes who it is: the log is the
    # order the threads ran in.
    s = int(atomic_add(counter, 0, 1.0))
    log[s] = threadIdx.x + blockDim.x * blockIdx.x


def rounds(log, counter):
    s = int(atomic_add(counter, 0, 1.0))
    log[s] = threadIdx.x + blockDim.x * blockIdx.x
    syncthreads()
    s = int(atomic_add(counter, 0, 1.0))
    log[s] = 1000 + threadIdx.x + blockDim.x * blockIdx.x


def block_sums(n, a, partial):
    # samples/1.Simple/reduction.py, verbatim.
    buf = shared(numpy.float64, 256)
    t = threadIdx.x

    acc = 0.0
    i = t + blockIdx.x * blockDim.x
    while i < n:
        acc += a[i]
        i += blockDim.x * gridDim.x
    buf[t] = acc
    syncthreads()

    s = 128
    while s > 0:
        if t < s:
            buf[t] = buf[t] + buf[t + s]
        syncthreads()
        s = s // 2

    if t == 0:
        partial[blockIdx.x] = buf[0]


def per_block(out, first):
    buf = shared(numpy.float64, 64)
    other = shared(numpy.float64, 64)
    t = threadIdx.x
    k = t + blockDim.x * blockIdx.x
    first[k] = buf[t]
    buf[t] = blockIdx.x + 1.0
    other[t] = -1.0
    syncthreads()
    out[k] = buf[(t + 1) % blockDim.x]


def histogram(n, values, counts):
    k = threadIdx.x + blockDim.x * blockIdx.x
    if k < n:
        atomic_add(counts, int(values[k]), 1.0)


def all_started(started, out):
    # Every thread of the block waits until every other has started, with no
    # barrier: only threads that really run at once get past the loop.
    atomic_add(started, blockIdx.x, 1.0)
    while started[blockIdx.x] < blockDim.x:
        pass
    out[threadIdx.x + blockDim.x * blockIdx.x] = 1.0


def raise_before_barrier(out):
    t = threadIdx.x
    if t == 3:
        raise ValueError("three")
    syncthreads()
    out[t] = 1.0


def two_raise(out):
    t = threadIdx.x
    if t == 2 or t == 5:
        raise IndexError("two or five")
    out[t] = 1.0


class HomeMade(Exception):
    pass


def raise_home_made(out):
    if threadIdx.x == 1:
        raise HomeMade("mine")
    out[threadIdx.x] = 1.0


def fill(n, out):
    i = threadIdx.x + blockDim.x * blockIdx.x
    if i < n:
        out[i] = i + 1.0


def uses_a_dict(out):
    d = {}
    d[0] = 2.0
    out[threadIdx.x] = d[0]


def thirds(s, out, values):
    out[0] = s / 3
    values[0] = values[0] + 1
    out[1] = values[1] * 2


def add_typed(n: int, a: NDArray[numpy.float64], b):
    k = threadIdx.x
    if k < n:
        b[k] = a[k]


def add_into(n: int, a, b):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        b[k] = a[k] + 1.0
        a[k] = -1.0


def _store(a, k, v):
    a[k] = v
    return 0


def doubled(n: int, x: In, y: Out):
    # x written through a device function, which the transcoder does not follow.
    k = threadIdx.x
    if k < n:
        y[k] = 2.0 * x[k]
        _store(x, k, -1.0)


def peek_out(n: int, y: Out):
    k = threadIdx.x
    if k < n:
        y[k] = y[k] + 1.0


def first_of_two(xs, out):
    k = threadIdx.x
    out[k] = xs[0][k] + xs[1][k]
    _store(xs[0], k, -1.0)


def first_of_two_in(xs: In, out):
    k = threadIdx.x
    out[k] = xs[0][k] + xs[1][k]
    _store(xs[0], k, -1.0)


def _barrier_helper(x):
    syncthreads()
    return x


def through_a_helper(out):
    out[threadIdx.x] = _barrier_helper(1.0)


sync_alias = syncthreads


def through_an_alias(out):
    sync_alias()
    out[threadIdx.x] = 1.0


def residual(out, x):
    # 1.0 in double; 0.0 in single precision when x is 2**24.
    out[0] = (x + 1.0) - x


def no_barrier(out):
    out[threadIdx.x] = math.sqrt(4.0) + abs(-1)


def subset_with_barrier(out):
    t = threadIdx.x
    out[t] = 1.0
    syncthreads()
    out[t] = out[t] + out[(t + 1) % blockDim.x]


def nudged(a, out):
    # 1.0 where adding 1e-8 changes the cell: always in double, never in
    # float32 -- which is what numpy 2 computes a float32 scalar plus a float in.
    k = threadIdx.x
    out[k] = 1.0 if a[k] + 1e-8 != a[k] else 0.0


def nudged_typed(a: NDArray[numpy.float32], out):
    k = threadIdx.x
    out[k] = 1.0 if a[k] + 1e-8 != a[k] else 0.0


def read_cells(u8, m, flags, f32, cells):
    # What a subscript reads, kept in a list as it is.
    cells[0] = u8[0] + 100
    cells[1] = m[1, 2]
    cells[2] = flags[0]
    cells[3] = f32[0]


def stored(u8, i8, i64, u64, f32, flags, n, nan, big):
    u8[0] = u8[0] + 100
    u8[1] = -1
    u8[2] = 300.7
    u8[3] = -1.5
    i8[0] = i8[0] + 1
    i64[0] = n * n
    i64[1] = -5 * n * n
    u64[0] = -1
    f32[0] = big
    f32[1] = -big
    f32[2] = 0.1
    flags[0] = 0.5
    flags[1] = nan
    flags[2] = 0.0
    flags[3] = 2


def stored_past_c(i32, u64, nan, inf, big):
    i32[0] = nan
    i32[1] = inf
    i32[2] = -inf
    i32[3] = big
    u64[0] = big
    u64[1] = nan


def add_atomically(u8, i8, i16, f32, olds):
    olds[0] = atomic_add(u8, 0, 100.0)
    olds[1] = atomic_add(i8, 0, 1.0)
    olds[2] = atomic_add(i16, 0, 1.7)
    olds[3] = atomic_add(f32, 0, 3e38)
    olds[4] = atomic_add(f32, 1, 1e-8)


def held_elsewhere(xs, t, d, out):
    buf = shared(numpy.uint8, 4)
    k = threadIdx.x
    buf[k] = 200
    buf[k] = buf[k] + 100
    out[k] = buf[k]
    out[4 + k] = 1.0 if xs[0][k] + 1e-8 != xs[0][k] else 0.0
    out[8 + k] = 1.0 if t[0][k] + 1e-8 != t[0][k] else 0.0
    xs[1][k] = xs[1][k] + 100
    d[k] = d[k] + 100


def keep_it(a, xs):
    xs[0] = a


def past_the_end(a, out):
    out[0] = a[4]


def complex_into_a_float(out, z):
    out[0] = z


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------


@check("selection: listed, usable, chosen only by name")
def check_selection():
    listed = hybridizer.backends()
    name, usable, detail = listed[-1]
    if name != "python" or not usable or "never chosen" not in detail:
        raise AssertionError("backends() lists %r" % (listed[-1],))
    if hybridizer.init("python") != "python":
        raise AssertionError("init(\"python\") answered something else")
    rows = [d for d in hybridizer.devices() if d[0] == "python"]
    if len(rows) != 1 or rows[0][1] != 0 or not rows[0][5]:
        raise AssertionError("devices() lists %r" % (rows,))
    for bad, kind in (({"device": 1}, RuntimeError), ({"device": "a"}, ValueError)):
        try:
            hybridizer.init("python", **bad)
        except kind:
            pass
        else:
            raise AssertionError("init(\"python\", %r) was accepted" % (bad,))
    return "%s; one device, %s" % (detail.split(",")[0], rows[0][2])


@check("host: outside a launch, threadIdx.x reads 0 as it always has")
def check_host():
    def host():
        return (threadIdx.x, threadIdx.y, blockIdx.z, blockDim.x, gridDim.y)

    if host() != (0, 0, 0, 1, 1):
        raise AssertionError("before any launch: %r" % (host(),))
    seen = set()
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            seen.add(host())

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        hc = kernel(block_sums)
        a = numpy.arange(512.0)
        partial = numpy.zeros(2)
        launch(hc, (2, 1), (256, 1), 512, a, partial)
    finally:
        stop.set()
        watcher.join()
    if seen != {(0, 0, 0, 1, 1)} or host() != (0, 0, 0, 1, 1):
        raise AssertionError("another thread, during a launch, read %r" % (seen,))
    z = shared(numpy.float64, 3)
    z[0] = 5.0
    if shared(numpy.float64, 3)[0] != 0.0 or syncthreads() is not None:
        raise AssertionError("shared() or syncthreads() changed on the host")
    a = numpy.zeros(2)
    if atomic_add(a, 0, 2.0) != 0.0 or a[0] != 2.0:
        raise AssertionError("atomic_add changed on the host")
    return "before, during (from another thread) and after a launch"


@check("order: ascending by default, the same every time")
def check_default_order():
    hc = kernel(claim_order)
    logs = []
    for _ in range(2):
        log = numpy.full(24, -1.0)
        launch(hc, (3, 1), (8, 1), log, numpy.zeros(1))
        logs.append(list(log))
    if logs[0] != [float(k) for k in range(24)] or logs[0] != logs[1]:
        raise AssertionError("ran in the order %s" % logs)
    return "3 blocks of 8, block by block, thread by thread"


@check("order: descending, and random with a seed")
def check_orders():
    hc = kernel(claim_order)

    def ran(**settings):
        log = numpy.full(24, -1.0)
        with hp.options(**settings):
            launch(hc, (3, 1), (8, 1), log, numpy.zeros(1))
        return [int(v) for v in log]

    if ran(order="descending") != list(range(23, -1, -1)):
        raise AssertionError("descending ran %s" % ran(order="descending"))
    first, again, other = ran(order="random", seed=1), ran(order="random", seed=1), ran(order="random", seed=2)
    if sorted(first) != list(range(24)) or first != again:
        raise AssertionError("random with seed 1 ran %s, then %s" % (first, again))
    if first == other or first == list(range(24)):
        raise AssertionError("seeds 1 and 2 ran the same order, or random did not shuffle")
    # A block runs whole before the next starts, whatever the order.
    for log in (first, other):
        blocks = [t // 8 for t in log]
        if any(blocks[k] != blocks[k - 1] for k in range(1, 24) if k % 8):
            raise AssertionError("two blocks interleaved: %s" % log)
    try:
        ran(order="sideways")
    except ValueError:
        pass
    else:
        raise AssertionError("order=\"sideways\" was accepted")
    return "seed 1: %s..." % first[:8]


@check("barrier: every thread is parked until the block has arrived")
def check_rounds():
    hc = kernel(rounds)
    for settings in ({}, {"order": "descending"}, {"order": "random", "seed": 5}):
        log = numpy.full(32, -1.0)
        with hp.options(**settings):
            launch(hc, (2, 1), (8, 1), log, numpy.zeros(1))
        log = [int(v) for v in log]
        for chunk in range(2):
            mine = log[16 * chunk: 16 * chunk + 16]
            b = mine[0] // 8                    # blocks run in the order too
            before, after = mine[:8], mine[8:]
            if sorted(before) != list(range(8 * b, 8 * b + 8)) or \
                    sorted(after) != list(range(1000 + 8 * b, 1008 + 8 * b)):
                raise AssertionError("%s: block %d ran %s" % (settings, b, mine))
            if not settings and (before != sorted(before) or after != sorted(after)):
                raise AssertionError("ascending, block %d ran %s" % (b, mine))
    return "ascending, descending and random: no thread passed the barrier early"


@check("barrier: the samples' reduction, in every schedule")
def check_reduction():
    hc = kernel(block_sums)
    n = 5000
    a = numpy.random.default_rng(3).random(n)
    done = []
    for settings in ({}, {"order": "descending"}, {"order": "random", "seed": 11},
                     {"free_running": True}):
        partial = numpy.zeros(4)
        with hp.options(**settings):
            launch(hc, (4, 1), (256, 1), n, a, partial)
        if abs(partial.sum() - a.sum()) > 1e-9 * a.sum():
            raise AssertionError("%s: %r, numpy %r" % (settings, partial.sum(), a.sum()))
        done.append(", ".join("%s=%s" % kv for kv in settings.items()) or "default")
    return "4 blocks of 256: %s" % "; ".join(done)


@check("shared memory: one array per block and call site, zeros at the start")
def check_shared():
    hc = kernel(per_block)
    for settings in ({}, {"order": "random", "seed": 3}, {"free_running": True}):
        out = numpy.zeros(3 * 64)
        first = numpy.full(3 * 64, -5.0)
        with hp.options(**settings):
            launch(hc, (3, 1), (64, 1), out, first)
        if (first != 0.0).any():
            raise AssertionError("%s: a block started with %s" % (settings, first[first != 0][:4]))
        want = numpy.repeat(numpy.arange(1.0, 4.0), 64)
        if not numpy.array_equal(out, want):
            raise AssertionError("%s: a thread read %s from its neighbour" % (settings, out[:4]))
    return "3 blocks, two call sites, in three schedules"


@check("atomics: indivisible when free-running")
def check_free_atomics():
    hc = kernel(histogram)
    n, bins = 2048, 8
    values = (numpy.arange(n) % bins).astype(numpy.float64)
    for dtype in (numpy.float64, numpy.int16):
        counts = numpy.zeros(bins, dtype=dtype)
        with hp.options(free_running=True):
            launch(hc, (8, 1), (256, 1), n, values, counts)
        if (counts != n // bins).any():
            raise AssertionError("%s: %s" % (dtype.__name__, counts))
    slots = numpy.full(512, -1.0)
    with hp.options(free_running=True):
        launch(kernel(claim_order), (2, 1), (256, 1), slots, numpy.zeros(1))
    if sorted(slots) != list(numpy.arange(512.0)):
        raise AssertionError("two threads claimed one slot")
    return "2048 increments into float64 and int16, 512 slots claimed once each"


@check("free-running: the threads of a block run at once")
def check_concurrent():
    hc = kernel(all_started)
    started = numpy.zeros(2)
    out = numpy.zeros(64)
    with hp.options(free_running=True):
        launch(hc, (2, 1), (32, 1), started, out)
    if not (out == 1.0).all() or list(started) != [32.0, 32.0]:
        raise AssertionError("out %s, started %s" % (out, started))
    return "32 threads each waited, without a barrier, for the 31 others"


@check("raise: a thread that dies before a barrier stalls nobody")
def check_raise_before_barrier():
    hc = kernel(raise_before_barrier)
    for settings in ({}, {"order": "descending"}, {"order": "random", "seed": 2},
                     {"free_running": True}):
        out = numpy.zeros(8)
        try:
            with hp.options(**settings):
                launch(hc, (1, 1), (8, 1), out)
        except ValueError as exc:
            for part in ("three", "thread (3, 0, 0) of block (0, 0, 0)", "in raise_before_barrier,",
                         "line %d" % (raise_before_barrier.__code__.co_firstlineno + 3)):
                if part not in str(exc):
                    raise AssertionError("%s: %r is not in %r" % (settings, part, str(exc)))
        else:
            raise AssertionError("%s: nothing raised" % (settings,))
        if list(out) != [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]:
            raise AssertionError("%s: the others wrote %s" % (settings, out))
    return "the seven others passed the barrier, in four schedules"


@check("raise: the first thread to raise, in the order they ran")
def check_first_raise():
    hc = kernel(two_raise)
    seen = []
    for order in ("ascending", "descending"):
        out = numpy.zeros(8)
        try:
            with hp.options(order=order):
                launch(hc, (1, 1), (8, 1), out)
        except IndexError as exc:
            seen.append(str(exc).split(" of block")[0].split("by ")[-1])
        if list(out) != [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]:
            raise AssertionError("%s: %s" % (order, out))
    if seen != ["thread (2, 0, 0)", "thread (5, 0, 0)"]:
        raise AssertionError("reported %s" % seen)
    return "ascending: %s; descending: %s" % tuple(seen)


@check("raise: a traceback that points at the kernel")
def check_traceback():
    hc = kernel(raise_before_barrier)
    try:
        launch(hc, (1, 1), (8, 1), numpy.zeros(8))
    except ValueError as exc:
        last = traceback.extract_tb(exc.__traceback__)[-1]
        line = raise_before_barrier.__code__.co_firstlineno + 3
        if (last.filename, last.lineno, last.name) != (__file__, line, "raise_before_barrier"):
            raise AssertionError("the traceback ends at %s" % (last,))
    hc = kernel(raise_home_made)
    try:
        launch(hc, (1, 1), (4, 1), numpy.zeros(4))
    except RuntimeError as exc:
        # As on a device, which has no module to find the class in; the
        # exception itself is the cause, with its own traceback.
        if not str(exc).startswith("HomeMade: mine") or not isinstance(exc.__cause__, HomeMade):
            raise AssertionError("raised %r, caused by %r" % (exc, exc.__cause__))
        last = traceback.extract_tb(exc.__cause__.__traceback__)[-1]
        if last.name != "raise_home_made":
            raise AssertionError("the cause's traceback ends at %s" % (last,))
    else:
        raise AssertionError("HomeMade was not raised")
    return "ends at %s line %d; a class of one's own is a RuntimeError caused by it" % (
        "raise_before_barrier", line)


@check("strict: refused as the transcoder refuses, by default")
def check_strict():
    os.environ.pop("HYBRIDIZER_PYTHON_STRICT", None)
    try:
        hybridizer.processfunction(uses_a_dict)
    except RuntimeError as exc:
        if "Dict literal" not in str(exc):
            raise AssertionError("refused as: %s" % exc)
    else:
        raise AssertionError("a dict literal was accepted")
    os.environ["HYBRIDIZER_PYTHON_STRICT"] = "0"
    try:
        with hp.options(strict=True):
            hybridizer.processfunction(uses_a_dict)
    except RuntimeError:
        pass
    else:
        raise AssertionError("strict=True did not win over HYBRIDIZER_PYTHON_STRICT=0")
    finally:
        os.environ.pop("HYBRIDIZER_PYTHON_STRICT", None)
    return "processfunction raised the transcoder's RuntimeError; strict=True beats the variable"


@check("strict off: a warning, and a kernel for this backend only")
def check_lenient():
    done = []
    for how in ("setting", "variable"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if how == "setting":
                with hp.options(strict=False):
                    hc = hybridizer.processfunction(uses_a_dict)
            else:
                os.environ["HYBRIDIZER_PYTHON_STRICT"] = "off"
                try:
                    hc = hybridizer.processfunction(uses_a_dict)
                finally:
                    os.environ.pop("HYBRIDIZER_PYTHON_STRICT", None)
        if len(caught) != 1 or caught[0].category is not hp.TranscodeWarning or \
                "Dict literal" not in str(caught[0].message) or caught[0].filename != __file__:
            raise AssertionError("%s: warned %s" % (how, [str(w.message) for w in caught]))
        if hc.get("target") != "python" or "Dict literal" not in hc.get("refused", ""):
            raise AssertionError("%s: the kernel dict is %r" % (how, hc))
        out = numpy.zeros(4)
        launch(hybridizer.compile(hc), (1, 1), (4, 1), out)
        if not (out == 2.0).all():
            raise AssertionError("%s: the kernel wrote %s" % (how, out))
        done.append(how)

    other = gpu()
    if other is None:
        return "by setting and by variable; no GPU here to refuse it"
    hybridizer.init(other)
    try:
        for name, call in (("compile", lambda: hybridizer.compile(dict(hc))),
                           ("launch", lambda: launch(dict(hc), (1, 1), (4, 1), numpy.zeros(4)))):
            try:
                call()
            except ValueError as exc:
                if "can only run on the python backend" not in str(exc) or "Dict literal" not in str(exc):
                    raise AssertionError("%s under %s refused it as: %s" % (name, other, exc))
            else:
                raise AssertionError("%s under %s took it" % (name, other))
    finally:
        hybridizer.init("python")
    return "by setting and by variable; %s refuses it by name in compile and launch" % other


@check("kernel dict: from a GPU to here, and back")
def check_round_trip():
    other = gpu()
    if other is None:
        return "skipped: no GPU on this machine"
    n = 300
    want = numpy.arange(1.0, n + 1.0)
    hybridizer.init(other)
    try:
        hc = kernel(fill)                          # transcoded and compiled for the GPU
        out = numpy.zeros(n)
        launch(hc, (2, 1), (256, 1), n, out)
        if not numpy.array_equal(out, want):
            raise AssertionError("%s wrote %s" % (other, out[:4]))
        hybridizer.init("python")
        out[:] = 0.0
        launch(hc, (2, 1), (256, 1), n, out)       # the same dict, run here
        if not numpy.array_equal(out, want) or hc["target"] != other:
            raise AssertionError("here: %s, target %s" % (out[:4], hc["target"]))
        hc = kernel(fill)                          # transcoded here, for CUDA
        hybridizer.init(other)
        hybridizer.compile(hc)                     # transcoded again for the GPU
        out[:] = 0.0
        launch(hc, (2, 1), (256, 1), n, out)
        if not numpy.array_equal(out, want) or hc["target"] != other:
            raise AssertionError("back on %s: %s, target %s" % (other, out[:4], hc["target"]))
    finally:
        hybridizer.init("python")
    return "%s -> python -> %s, the same numbers" % (other, other)


def precision_warnings(action, filter_action="default"):
    """What `action` warned, PrecisionWarning only, under a filter of its own."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.simplefilter(filter_action, hybridizer.PrecisionWarning)
        action()
    return [w for w in caught if w.category is hybridizer.PrecisionWarning]


def said(caught, where, backend):
    """Whether `caught` is one warning, from this file, naming `where` and `backend`."""
    text = "%s: single precision is not supported yet on the %s backend; the kernel runs in double " \
           "precision" % (where, backend)
    return len(caught) == 1 and str(caught[0].message) == text and caught[0].filename == __file__


@check("precision: double everywhere; single warns where it is not supported")
def check_precision():
    category = hybridizer.PrecisionWarning
    if not issubclass(category, UserWarning) or category.__module__ != "hybridizer":
        raise AssertionError("hybridizer.PrecisionWarning is %r" % (category.__mro__,))
    plain = {t: hybridizer.processfunction(residual, target=t) for t in ("cuda", "hip", "metal", None)}

    # None and "double": what no precision gives, to the byte, and not a word.
    def doubles():
        for target in plain:
            for precision in (None, "double"):
                hc = hybridizer.processfunction(residual, target=target, precision=precision)
                if hc["source"] != plain[target]["source"] or "precision" in hc:
                    raise AssertionError("target %s, precision %r: another kernel" % (target, precision))
    caught = precision_warnings(doubles, "always")
    if caught:
        raise AssertionError("precision double warned: %s" % [str(w.message) for w in caught])

    # "single" where it is not supported: a warning naming the backend, once
    # per call site, and the double kernel. No target is this backend's.
    for target, backend in (("cuda", "cuda"), ("hip", "hip"), (None, "python")):
        kernels = []
        caught = precision_warnings(lambda: [kernels.append(hybridizer.processfunction(
            residual, target=target, precision="single")) for _ in range(3)])
        if not said(caught, "processfunction", backend):
            raise AssertionError("target %s warned %s" % (target, [str(w.message) for w in caught]))
        if any(hc["source"] != plain[target]["source"] or "precision" in hc for hc in kernels):
            raise AssertionError("target %s, precision single: not the double kernel" % target)

    # Metal's single-precision kernel, run here: Python's floats, said by
    # compile and by launch, and the dict left as Metal's.
    single = hybridizer.processfunction(residual, target="metal", precision="single")
    if single.get("precision") != "single" or single["source"] == plain["metal"]["source"]:
        raise AssertionError("target metal, precision single: %r" % (single.get("precision"),))
    kept = dict(single)
    out = numpy.zeros(1, numpy.float32)
    caught = precision_warnings(lambda: hybridizer.compile(single))
    if not said(caught, "compile", "python"):
        raise AssertionError("compile warned %s" % [str(w.message) for w in caught])
    caught = precision_warnings(lambda: [launch(single, (1, 1), (1, 1), out, 2.0 ** 24) for _ in range(3)])
    if not said(caught, "launch", "python"):
        raise AssertionError("launch warned %s" % [str(w.message) for w in caught])
    if out[0] != 1.0 or single.get("precision") != "single" or single["target"] != "metal":
        raise AssertionError("ran as %s, the dict now %s/%s" % (out[0], single["target"], single.get("precision")))

    # Made an error, the warning is the exception, and nothing has changed.
    kept["boundscheck"] = single["boundscheck"]
    for name, action in (("processfunction cuda", lambda: hybridizer.processfunction(
                             residual, target="cuda", precision="single")),
                         ("processfunction", lambda: hybridizer.processfunction(residual, precision="single")),
                         ("compile", lambda: hybridizer.compile(single, boundscheck=False)),
                         ("launch", lambda: launch(single, (1, 1), (1, 1), out, 2.0 ** 24))):
        out[0] = 7.0
        try:
            precision_warnings(action, "error")
        except category:
            pass
        else:
            raise AssertionError("%s: the warning made an error did not raise" % name)
        if single != kept or out[0] != 7.0:
            raise AssertionError("%s: raised, and changed the kernel or ran it" % name)

    # Anything else is refused, as before.
    for bad, kind in (("half", ValueError), ("Single", ValueError), (32, TypeError)):
        for target in ("cuda", "metal", None):
            try:
                hybridizer.processfunction(residual, target=target, precision=bad)
            except kind:
                pass
            else:
                raise AssertionError("precision=%r was accepted for target %s" % (bad, target))

    # A GPU backend's compile of Metal's single kernel transcodes it again in
    # double, warned first. In a process of its own, where no backend has been
    # chosen, so that cudajitcode's is CUDA's whatever this machine has.
    script = textwrap.dedent('''
        import sys
        import warnings
        sys.path.insert(0, %r)
        import hybridizer
        from hybridizer import cuda


        def residual(out, x):
            out[0] = (x + 1.0) - x


        single = hybridizer.processfunction(residual, target="metal", precision="single")
        kept = dict(single)
        with warnings.catch_warnings():
            warnings.simplefilter("error", hybridizer.PrecisionWarning)
            try:
                cuda.cudajitcode(single)
            except hybridizer.PrecisionWarning as exc:
                print("raised:", exc)
        print("unchanged:", single == kept)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            try:
                cuda.cudajitcode(single)
            except RuntimeError:
                pass
        for w in caught:
            print("warned: %%s:%%d: %%s" %% (w.category.__name__, w.lineno, w.message))
        print("now:", single["target"], single.get("precision"))
    ''' % SRC)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "elsewhere.py")
        with open(path, "w") as f:
            f.write(script)
        env = dict(os.environ)
        env.pop("HYBRIDIZER_BACKEND", None)
        proc = subprocess.run([sys.executable, path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=env, timeout=120)
    text = proc.stdout.decode("utf-8", "replace")
    message = "cudajitcode: single precision is not supported yet on the cuda backend; the kernel runs " \
              "in double precision"
    if proc.returncode != 0 or text.splitlines() != [
            "raised: " + message, "unchanged: True", "warned: PrecisionWarning:25: " + message,
            "now: cuda None"]:
        raise AssertionError("the process of its own said:\n%s" % text)

    other = gpu()
    if other is None:
        return "cuda, hip and here warn once per call site; a GPU backend's compile too; no GPU here"
    hybridizer.init(other)
    try:
        single = hybridizer.processfunction(residual, target="metal", precision="single")
        out = numpy.zeros(1, numpy.float32)
        caught = precision_warnings(lambda: launch(hybridizer.compile(single), (1, 1), (1, 1), out, 2.0 ** 24))
        if other == "metal":
            ok = not caught and out[0] == 0.0 and single.get("precision") == "single"
        else:
            ok = said(caught, "compile", other) and out[0] == 1.0 and "precision" not in single
        if not ok:
            raise AssertionError("under %s: warned %s, wrote %s" % (other, [str(w.message) for w in caught],
                                                                    out[0]))
    finally:
        hybridizer.init("python")
    return "cuda, hip and here warn once per call site; %s ran it in %s" % (
        other, "single" if other == "metal" else "double, warned")


@check("compile: nothing to compile, and launch still wants it called")
def check_compile():
    hc = hybridizer.processfunction(fill)
    try:
        launch(hc, (1, 1), (4, 1), 4, numpy.zeros(4))
    except RuntimeError as exc:
        if "has not been linked" not in str(exc):
            raise AssertionError("refused as: %s" % exc)
    else:
        raise AssertionError("a kernel that was never compiled launched")
    same = hybridizer.compile(hc, boundscheck=False)
    if same is not hc or hc["boundscheck"] is not False or "intermediate" in hc:
        raise AssertionError("compile answered %r" % (sorted(same),))
    for bad, kind in ((42, TypeError), ({}, TypeError), ({"kernelname": "k", "target": "cuda"}, ValueError)):
        try:
            hybridizer.compile(bad)
        except kind:
            pass
        else:
            raise AssertionError("compile(%r) was accepted" % (bad,))
    return "the same dict, boundscheck recorded; non-kernels refused"


@check("arguments: the launch's refusals and conversions")
def check_arguments():
    from numpy.typing import NDArray  # noqa: F401 -- the annotation below

    hc = kernel(fill)
    refusals = [
        ((4,), TypeError, "takes 2 argument(s), 1 given"),
        ((4, numpy.zeros(4, dtype=numpy.float16)), RuntimeError, "a dtype no kernel can hold: 'e'"),
        ((4, numpy.zeros(0)), RuntimeError, "an empty axis"),
        ((4, numpy.zeros(4, dtype=">f8")), RuntimeError, "native byte order"),
        ((4, "text"), RuntimeError, "Error marshalling parameter 2"),
        ((4, [1.0, "a"]), RuntimeError, "Error marshalling parameter 2"),
    ]
    for args, kind, text in refusals:
        try:
            launch(hc, (1, 1), (4, 1), *args)
        except kind as exc:
            if text not in str(exc):
                raise AssertionError("%r refused as %s" % (args, exc))
        else:
            raise AssertionError("%r was accepted" % (args,))
    for grid, block in (((0, 1), (4, 1)), ((1, 1), (1025, 1))):
        try:
            launch(hc, grid, block, 4, numpy.zeros(4))
        except RuntimeError as exc:
            if "the launch was refused" not in str(exc):
                raise
        else:
            raise AssertionError("grid %s block %s was accepted" % (grid, block))
    typed = kernel(add_into)
    try:
        launch(typed, (1, 1), (4, 1), 2.5, numpy.zeros(4), numpy.zeros(4))
    except RuntimeError as exc:
        if "Error marshalling parameter 1" not in str(exc):
            raise
    else:
        raise AssertionError("2.5 was taken for `n: int`")

    # A numpy scalar arrives as the Python number it holds; a list comes back
    # written, and holding Python numbers, as a device's read-back leaves it.
    hc = kernel(thirds)
    out = numpy.zeros(2)
    values = [numpy.int32(4), numpy.float32(1.5)]
    launch(hc, (1, 1), (1, 1), numpy.float32(1.0), out, values)
    if out[0] != 1.0 / 3.0 or out[1] != 3.0 or values != [5, 1.5] or type(values[1]) is not float:
        raise AssertionError("out %s, values %r" % (out, values))

    # Read-only: copied, an input the kernel's writes do not reach; mapped,
    # written through, and read-only again after.
    a = numpy.arange(8.0)
    a.flags.writeable = False
    b = numpy.zeros(8)
    launch(typed, (1, 1), (8, 1), 8, a, b, arrays="copy")
    if not numpy.array_equal(a, numpy.arange(8.0)) or not numpy.array_equal(b, numpy.arange(1.0, 9.0)):
        raise AssertionError("copy: a %s, b %s" % (a, b))
    launch(typed, (1, 1), (8, 1), 8, a, b, arrays="map")
    if not (a == -1.0).all() or a.flags.writeable:
        raise AssertionError("map: a %s, writeable %s" % (a, a.flags.writeable))
    return "%d refusals, numpy scalars, a list, read-only inputs" % (len(refusals) + 3)


def refused(what, said, action, kind=Exception):
    try:
        action()
    except kind as exc:
        if said not in str(exc):
            raise AssertionError("%s refused as: %s" % (what, exc))
        return 1
    raise AssertionError("%s was accepted" % what)


@check("In and Out: what a device would bring back, and only that")
def check_directions():
    hc = kernel(doubled)
    # Copied, x is an input: what the kernel writes into it is not brought
    # back. Mapped, it is the caller's memory.
    for mode, after in (("copy", [0.0, 1.0, 2.0, 3.0]), ("map", [-1.0] * 4)):
        x, y = numpy.arange(4.0), numpy.zeros(4)
        launch(hc, (1, 1), (4, 1), 4, x, y, arrays=mode)
        if list(x) != after or list(y) != [0.0, 2.0, 4.0, 6.0]:
            raise AssertionError("%s: x %s, y %s" % (mode, x, y))
    # One array as In and as Out is one range, which comes back.
    a = numpy.arange(4.0)
    launch(hc, (1, 1), (4, 1), 4, a, a, arrays="copy")
    if list(a) != [-1.0] * 4:
        raise AssertionError("one array, In and Out: %s" % a)
    # A read-only view of an Out array's memory comes back with it: written
    # through for the launch, read-only again after.
    base = numpy.arange(4.0)
    view = base.view()
    view.flags.writeable = False
    launch(hc, (1, 1), (4, 1), 4, view, base, arrays="copy")
    if list(base) != [-1.0] * 4 or view.flags.writeable:
        raise AssertionError("a read-only In view of an Out array: %s, writeable %s"
                             % (base, view.flags.writeable))
    # An In list is not read back, nor what it holds; copied, its arrays are
    # inputs too.
    xs, out = [numpy.arange(4.0), numpy.ones(4)], numpy.zeros(4)
    first = xs[0]
    launch(kernel(first_of_two_in), (1, 1), (4, 1), xs, out, arrays="copy")
    if xs[0] is not first or list(first) != [0.0, 1.0, 2.0, 3.0] or list(out) != [1.0, 2.0, 3.0, 4.0]:
        raise AssertionError("an In list: %s, out %s" % (xs, out))
    # Out is handed over as itself: the kernel sees what the array held,
    # where a device would not have sent it (docs/architecture.md).
    y = numpy.full(4, 5.0)
    launch(kernel(peek_out), (1, 1), (4, 1), 4, y, arrays="copy")
    if list(y) != [6.0] * 4:
        raise AssertionError("an Out array read before it is written: %s" % y)
    # Out refused where nothing comes back, in the extension's words.
    ro = numpy.zeros(4)
    ro.flags.writeable = False
    count = 0
    for given, said in ((2.5, "Parameter 3 is annotated Out and was given a float, which nothing is "
                              "copied back into; Out is for an array or a list"),
                        (numpy.float32(1.0), "was given a numpy.float32, which"),
                        (numpy.zeros(()), "was given a numpy.ndarray, which"),
                        ((1.0,), "was given a tuple, which"),
                        (ro, "Parameter 3 is annotated Out and was given a read-only array, which is "
                             "never copied back; make it writeable, or remove Out")):
        count += refused(repr(given), said,
                         lambda: launch(hc, (1, 1), (4, 1), 4, numpy.zeros(4), given), RuntimeError)
    return "copied and mapped, one range, read-only views, lists; %d refusals" % count


@check("device arrays: the host's memory, and kept to their backend")
def check_device_arrays():
    hc = kernel(doubled)
    moved = hybridizer._hybridizer._transfer_info()
    d = hybridizer.device_array(numpy.arange(8.0)[::2])
    if type(d) is not hp.DeviceArray or (d.shape, str(d.dtype), d.ndim, d.nbytes, d.backend,
                                         d.device) != ((4,), "float64", 1, 32, "python", 0):
        raise AssertionError("made %r" % (d,))
    if repr(d) != "DeviceArray(shape=(4,), dtype=float64, backend='python')":
        raise AssertionError("repr %r" % (d,))
    # In and Out change nothing for it: what the kernel writes stays, copied
    # or mapped, and the same device array twice is the same memory.
    y = hybridizer.device_array(numpy.zeros(4))
    launch(hc, (1, 1), (4, 1), 4, d, y, arrays="copy")
    if list(d.to_host()) != [-1.0] * 4 or list(y.to_host()) != [0.0, 4.0, 8.0, 12.0]:
        raise AssertionError("In and Out device arrays: %s %s" % (d.to_host(), y.to_host()))
    d.copy_from(numpy.arange(4.0))
    launch(hc, (1, 1), (4, 1), 4, d, d, arrays="map")
    if list(d.to_host()) != [-1.0] * 4:
        raise AssertionError("one device array twice: %s" % d.to_host())
    # In a list it is its cells for the launch, and itself again after.
    d.copy_from(numpy.arange(4.0))
    pair, out = [d, numpy.ones(4)], numpy.zeros(4)
    launch(kernel(first_of_two), (1, 1), (4, 1), pair, out)
    if pair[0] is not d or list(out) != [1.0, 2.0, 3.0, 4.0] or list(d.to_host()) != [-1.0] * 4:
        raise AssertionError("in a list: %r, out %s" % (pair[0], out))
    if hybridizer._hybridizer._transfer_info() != moved:
        raise AssertionError("the extension copied something for the python backend")
    count = refused("DeviceArray()", "cannot create", lambda: hp.DeviceArray(), TypeError)
    e = hybridizer.device_empty((2, 2), numpy.int32)
    if type(e) is not hp.DeviceArray or (e.shape, str(e.dtype), e.nbytes) != ((2, 2), "int32", 16):
        raise AssertionError("device_empty made %r" % (e,))
    if hybridizer.device_empty(3).dtype != numpy.float64:
        raise AssertionError("device_empty's default dtype")
    count += refused("device_empty, an empty axis",
                     "every axis of shape must have at least one cell, not (0, 3)",
                     lambda: hybridizer.device_empty((0, 3)), ValueError)
    count += refused("device_empty, float16", "a dtype no kernel can hold",
                     lambda: hybridizer.device_empty(3, numpy.float16), RuntimeError)
    if hybridizer._hybridizer._transfer_info() != moved:
        raise AssertionError("device_empty copied something")
    d.free()
    d.free()
    for what, action in (("to_host", d.to_host), ("copy_from", lambda: d.copy_from(numpy.zeros(4))),
                         ("launch", lambda: launch(hc, (1, 1), (4, 1), 4, d, numpy.zeros(4)))):
        count += refused(what, "has been freed", action, RuntimeError)
    if repr(d) != "DeviceArray(shape=(4,), dtype=float64, backend='python', freed)":
        raise AssertionError("freed, repr %r" % (d,))

    other = gpu()
    if other is None:
        return "%d refusals; no GPU here for the other backend's" % count
    mine = hybridizer.device_array(numpy.arange(4.0))
    hybridizer.init(other)
    try:
        theirs = hybridizer.device_array(numpy.zeros(4))
        count += refused("python's under " + other, "A device array argument was allocated under "
                         "python, and the backend in use is %s: a device array is only usable under "
                         "the backend it was allocated in" % other,
                         lambda: launch(hybridizer.compile(hybridizer.processfunction(doubled)),
                                        (1, 1), (4, 1), 4, [mine], numpy.zeros(4)), RuntimeError)
        if list(mine.to_host()) != [0.0, 1.0, 2.0, 3.0]:
            raise AssertionError("to_host under %s: %s" % (other, mine.to_host()))
        hybridizer.init("python")
        count += refused(other + "'s under python", "A device array argument was allocated under %s, "
                         "and the backend in use is python: a device array is only usable under the "
                         "backend it was allocated in" % other,
                         lambda: launch(hc, (1, 1), (4, 1), 4, theirs, numpy.zeros(4)), RuntimeError)
        count += refused(other + "'s typed, under python", "allocated under %s" % other,
                         lambda: launch(kernel(add_typed), (1, 1), (4, 1), 4, theirs, numpy.zeros(4)),
                         RuntimeError)
    finally:
        hybridizer.init("python")
    return "%d refusals, %s's among them" % (count, other)


def on_each(fn, grid, block, make):
    """fn launched here on the arguments make() answers, and where a GPU is
    usable there too, on new ones, with any warning an error:
    [(backend, arguments)]."""
    runs = []
    for backend in ("python", gpu()):
        if backend is None:
            continue
        hybridizer.init(backend)
        try:
            args = make()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                launch(kernel(fn), grid, block, *args)
        finally:
            hybridizer.init("python")
        runs.append((backend, args))
    return runs


def wrapped64(x):
    """x as an int64 holds it: modulo 2**64, signed."""
    return (x + 2 ** 63) % 2 ** 64 - 2 ** 63


@check("cells: read as the device reads them, a double or an integer")
def check_cell_reads():
    backends = []
    for fn in (nudged, nudged_typed):
        runs = on_each(fn, (1, 1), (4, 1), lambda: (numpy.ones(4, dtype=numpy.float32), numpy.zeros(4)))
        for backend, (a, out) in runs:
            if list(out) != [1.0] * 4:
                raise AssertionError("%s on %s: a float32 1.0 plus 1e-8 is 1.0: %s"
                                     % (fn.__name__, backend, out))
            if backend not in backends:
                backends.append(backend)
    # Copied and mapped, a read-only array as well: the kernel's view of
    # whatever it is handed, and the caller's array as it was.
    for mode in ("copy", "map"):
        a, out = numpy.ones(4, dtype=numpy.float32), numpy.zeros(4)
        a.flags.writeable = False
        launch(kernel(nudged_typed), (1, 1), (4, 1), a, out, arrays=mode)
        if list(out) != [1.0] * 4 or a.flags.writeable or type(a) is not numpy.ndarray:
            raise AssertionError("%s, read-only: %s" % (mode, out))

    def cells():
        return (numpy.array([200], dtype=numpy.uint8), numpy.arange(6, dtype=numpy.int64).reshape(2, 3),
                numpy.array([True]), numpy.array([0.1], dtype=numpy.float32), [0, 0, 0, 0])
    want = [300, 5, True, float(numpy.float32(0.1))]
    for backend, args in on_each(read_cells, (1, 1), (1, 1), cells):
        got = args[-1]
        if got != want or [type(v) for v in got] != [int, int, bool, float]:
            raise AssertionError("%s read %r" % (backend, got))

    # The view itself: the same memory, an ndarray still, a row of it a view
    # too -- m[1][2] reads a cell here, and traps on a device -- its cells
    # Python's numbers when iterated over, complex ones too.
    view = _interpreter._kernel_array(numpy)
    rows = numpy.arange(4.0, dtype=numpy.float32).reshape(2, 2)
    v = rows.view(view)
    z = numpy.array([1 + 2j], dtype=numpy.complex64).view(view)
    if not (isinstance(v, numpy.ndarray) and numpy.shares_memory(v, rows) and type(v[1]) is view
            and [type(x) for x in v[1]] == [float, float] and type(v[1][0]) is float
            and z[0] == 1 + 2j and type(z[0]) is complex):
        raise AssertionError("the view: %r, %r" % (v, z))
    return "float32 1.0 + 1e-8 untyped and typed, uint8 + 100, 2-D, bool, on %s" % \
        " and ".join(backends)


@check("cells: stored as the device stores them, wrapped and rounded")
def check_cell_stores():
    n = 2 ** 32 + 10

    def arrays():
        return (numpy.array([200, 0, 0, 0], dtype=numpy.uint8), numpy.array([127], dtype=numpy.int8),
                numpy.zeros(2, dtype=numpy.int64), numpy.zeros(1, dtype=numpy.uint64),
                numpy.zeros(3, dtype=numpy.float32), numpy.zeros(4, dtype=numpy.bool_),
                n, math.nan, 1e40)
    # Integers modulo 2**bits, after a float is truncated toward zero into an
    # int64; float32 to infinity; a bool cell the number's truth.
    want = [[44, 255, 44, 255], [-128], [wrapped64(n * n), wrapped64(-5 * n * n)],
            [2 ** 64 - 1], [math.inf, -math.inf, float(numpy.float32(0.1))],
            [True, True, False, True]]
    backends = []
    for backend, args in on_each(stored, (1, 1), (1, 1), arrays):
        got = [a.tolist() for a in args[:6]]
        if got != want:
            raise AssertionError("%s stored %s" % (backend, got))
        backends.append(backend)

    # NaN, an infinity and a float past the int64 range into an integer cell:
    # C leaves the conversion undefined, and the devices disagree -- measured,
    # NaN into a uint64 cell is 0 on Metal and HIP and 2**63 on CUDA, 1e40
    # into an int32 cell -1 on Metal and CUDA and 0 on HIP. Here it is NaN to
    # 0 and the range's nearest end, never an exception; a device has only to
    # run it.
    def past_c():
        return (numpy.ones(4, dtype=numpy.int32), numpy.ones(2, dtype=numpy.uint64),
                math.nan, math.inf, 1e40)
    for backend, args in on_each(stored_past_c, (1, 1), (1, 1), past_c):
        got = [a.tolist() for a in args[:2]]
        if backend == "python" and got != [[0, -1, 0, -1], [2 ** 63 - 1, 0]]:
            raise AssertionError("python stored %s where C says nothing" % got)
    # A slice, an array: numpy's to store, as it always was.
    view = numpy.zeros(4, dtype=numpy.uint8).view(_interpreter._kernel_array(numpy))
    view[1:3] = numpy.array([7, 8])
    view[3] = 300
    if view.tolist() != [0, 7, 8, 44]:
        raise AssertionError("a slice, then a cell: %s" % view.tolist())
    return "uint8, int8, int64, uint64, float32 and bool cells, no warning, on %s; NaN and a float " \
        "past the range into an integer cell, here only" % " and ".join(backends)


@check("atomics: in the cell's type, a small integer one wrapping")
def check_cell_atomics():
    def arrays():
        return (numpy.array([200], dtype=numpy.uint8), numpy.array([127], dtype=numpy.int8),
                numpy.array([5], dtype=numpy.int16), numpy.array([3e38, 1.0], dtype=numpy.float32),
                numpy.zeros(5))
    want = [[44], [-128], [6], [math.inf, 1.0], [200.0, 127.0, 5.0, float(numpy.float32(3e38)), 1.0]]
    backends = []
    for backend, args in on_each(add_atomically, (1, 1), (1, 1), arrays):
        got = [a.tolist() for a in args]
        if got != want:
            raise AssertionError("%s: %s" % (backend, got))
        backends.append(backend)
    return "uint8 200 + 100, int8 127 + 1, int16 5 + 1.7, float32 past its range and + 1e-8, on %s" % \
        " and ".join(backends)


@check("cells: shared, device arrays, lists and tuples; the caller's arrays")
def check_cells_everywhere():
    f = numpy.ones(4, dtype=numpy.float32)
    u = numpy.full(4, 200, dtype=numpy.uint8)
    d = hybridizer.device_array(numpy.full(4, 200, dtype=numpy.uint8))
    for mode in ("map", "copy"):
        u[:] = 200
        d.copy_from(numpy.full(4, 200, dtype=numpy.uint8))
        xs, out = [f, u], numpy.zeros(12)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            launch(kernel(held_elsewhere), (1, 1), (4, 1), xs, (f,), d, out, arrays=mode)
        if list(out) != [44.0] * 4 + [1.0] * 8:
            raise AssertionError("%s: shared, list, tuple: %s" % (mode, out))
        if xs[0] is not f or xs[1] is not u or list(u) != [44] * 4:
            raise AssertionError("%s: the list holds %r" % (mode, xs))
        host = d.to_host()
        if list(host) != [44] * 4 or type(host) is not numpy.ndarray or type(d._cells) is not numpy.ndarray:
            raise AssertionError("%s: the device array: %r" % (mode, host))
    # The kernel's view stored into a list is the caller's array again.
    a, xs = numpy.zeros(2), [0.0]
    launch(kernel(keep_it), (1, 1), (1, 1), a, xs)
    if xs[0] is not a:
        raise AssertionError("a list was left holding %r" % (xs[0],))
    # A read or a store that raises points at the kernel's line, not the
    # view's: in launch's message, and at the end of the traceback.
    for fn, args, kind in ((past_the_end, (numpy.zeros(4), numpy.zeros(1)), IndexError),
                           (complex_into_a_float, (numpy.zeros(1), 1j), TypeError)):
        try:
            launch(kernel(fn), (1, 1), (1, 1), *args)
        except kind as exc:
            tb = exc.__traceback__
            while tb.tb_next is not None:
                tb = tb.tb_next
            if "in %s, " % fn.__name__ not in str(exc) or tb.tb_frame.f_code.co_name != fn.__name__:
                raise AssertionError("%s: %s, last frame %s"
                                     % (fn.__name__, exc, tb.tb_frame.f_code.co_name))
        else:
            raise AssertionError("%s raised nothing" % fn.__name__)
    return "uint8 shared, float32 in a list and a tuple, uint8 in a list and a device array; " \
        "a read past the end and a complex store raised at the kernel's line"


@check("loop or threads: the barrier is found where it is")
def check_barrier_found():
    found = {fn.__name__: _interpreter.may_reach_barrier(fn)
             for fn in (block_sums, through_a_helper, through_an_alias, no_barrier, fill)}
    want = {"block_sums": True, "through_a_helper": True, "through_an_alias": True,
            "no_barrier": False, "fill": False}
    if found != want:
        raise AssertionError("found %s" % found)
    for fn in (through_a_helper, through_an_alias):
        out = numpy.zeros(16)
        launch(kernel(fn), (1, 1), (16, 1), out)
        if not (out == 1.0).all():
            raise AssertionError("%s wrote %s" % (fn.__name__, out))
    return "through a device function and an alias; none in math.sqrt"


@check("threads: named after their block and thread")
def check_names():
    names = []

    def record(out):
        names.append(threading.current_thread().name)
        syncthreads()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hp.TranscodeWarning)
        with hp.options(strict=False):
            hc = hybridizer.compile(hybridizer.processfunction(record))
    launch(hc, (2, 1), (2, 2), numpy.zeros(1))
    want = ["block (%d, 0, 0) thread (%d, %d, 0)" % (b, x, y)
            for b in range(2) for y in range(2) for x in range(2)]
    if names != want:
        raise AssertionError("named %s" % names)
    return ", ".join(names[:2]) + "..."


@check("only: a chosen thread, or a few around a barrier")
def check_only():
    hc = kernel(fill)
    out = numpy.zeros(32)
    with hp.options(only=[(1, 5)]):
        launch(hc, (2, 1), (16, 1), 32, out)
    if list(numpy.flatnonzero(out)) != [21] or out[21] != 22.0:
        raise AssertionError("only (1, 5) wrote %s" % numpy.flatnonzero(out))
    out[:] = 0.0
    with hp.options(only=lambda block, thread: thread[0] % 4 == 0):
        launch(hc, (2, 1), (16, 1), 32, out)
    if list(numpy.flatnonzero(out)) != list(range(0, 32, 4)):
        raise AssertionError("a predicate wrote %s" % numpy.flatnonzero(out))
    # Two threads of eight around a barrier: it waits for those two only, and
    # what the others would have written is not there.
    hc = kernel(subset_with_barrier)
    out = numpy.zeros(8)
    with hp.options(only=[((0,), (2,)), (0, (3, 0, 0))]):
        launch(hc, (1, 1), (8, 1), out)
    if list(out) != [0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0]:
        raise AssertionError("two threads around a barrier wrote %s" % out)
    return "one thread of 32; a predicate; two threads of 8 through a barrier"


def spin_at_barriers(n, out):
    i = 0
    while i < n:
        syncthreads()
        i += 1
    out[threadIdx.x] = 1.0


def busy_before_barrier(n, out):
    # Writes its cell all the time it is busy: a thread left running after
    # launch has raised shows in the array.
    i = threadIdx.x
    k = 0
    while k < n:
        out[i] = k + 1.0
        k += 1
    syncthreads()
    out[i] = -1.0


def swallows_one(n, out):
    # Takes the first interruption for an error of its own, and carries on:
    # it has to be interrupted again.
    i = threadIdx.x
    k = 0
    try:
        while k < n:
            out[i] = k + 1.0
            k += 1
    except BaseException:
        pass
    while k < 2 * n:
        out[i] = k + 1.0
        k += 1
    syncthreads()


def exits_while_others_work(n, out, started):
    i = threadIdx.x
    if i == 0:
        while atomic_add(started, 0, 0.0) < blockDim.x - 1:
            pass
        raise SystemExit(3)
    out[i] = 1.0
    atomic_add(started, 0, 1.0)
    k = 1
    while k < n:
        out[i] = k + 1.0
        k += 1
    syncthreads()


@check("interrupt: Ctrl-C stops a launch, in every schedule")
def check_interrupt():
    import _thread
    import signal
    import time

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hp.TranscodeWarning)
        with hp.options(strict=False):              # try/except: refused by the transcoder
            stubborn = hybridizer.compile(hybridizer.processfunction(swallows_one))
            exits = hybridizer.compile(hybridizer.processfunction(exits_while_others_work))
    threads = ({}, {"free_running": True}, {"order": "random"})
    loop = ({"only": [(0, 0)]},)
    # On the calling thread, the loop's, an interruption is the kernel's own
    # KeyboardInterrupt, which swallows_one swallows as any Python code may.
    kernels = ((kernel(spin_at_barriers), 10 ** 8, threads + loop),
               (kernel(busy_before_barrier), 10 ** 9, threads + loop),
               (stubborn, 10 ** 9, threads))
    # interrupt_main does nothing where SIGINT is ignored, as in a shell's
    # background job; Ctrl-C is what this check is about, so it is restored.
    handler = signal.getsignal(signal.SIGINT)
    if handler is not signal.default_int_handler:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    before = threading.active_count()
    took = []
    # Keep several active workers in the timed check. check_concurrent tests
    # 32 threads independently of the OS scheduler's wake-up latency.
    block_size = 4
    block = (block_size, 1)
    try:
        for hc, n, schedules in kernels:
            for settings in schedules:
                out = numpy.zeros(block_size)
                timer = threading.Timer(0.5, _thread.interrupt_main)
                start = time.perf_counter()
                timer.start()
                try:
                    with hp.options(**settings):
                        launch(hc, (100, 1), block, n, out)
                except KeyboardInterrupt:
                    took.append(time.perf_counter() - start)
                else:
                    raise AssertionError("%s, %s: the launch ran to its end" % (hc["kernelname"], settings))
                finally:
                    timer.cancel()
                    timer.join()
                where = "%s, %s" % (hc["kernelname"], settings)
                if took[-1] > 2.5:
                    raise AssertionError("%s: stopped %.1f s after the interrupt" % (where, took[-1] - 0.5))
                # Every thread the launch started has ended before it raised,
                # and nothing writes into the array afterwards.
                left = [t.name for t in threading.enumerate()][before:]
                if threading.active_count() != before:
                    raise AssertionError("%s: %d threads alive after launch raised: %s"
                                         % (where, threading.active_count() - before, left[:3]))
                then = out.copy()
                time.sleep(0.1)
                if not numpy.array_equal(out, then):
                    raise AssertionError("%s: the array changed after launch raised" % where)
    finally:
        signal.signal(signal.SIGINT, handler)
    # A GPU thread that ends the launch -- exit, a debugger told to quit --
    # stops the others running at the same time, as Ctrl-C does.
    out = numpy.zeros(block_size)
    started = numpy.zeros(1)
    start = time.perf_counter()
    try:
        with hp.options(free_running=True):
            launch(exits, (1, 1), block, 10 ** 9, out, started)
    except SystemExit as exc:
        if exc.code != 3 or time.perf_counter() - start > 2.5:
            raise AssertionError("exit %r after %.1f s" % (exc.code, time.perf_counter() - start))
    else:
        raise AssertionError("a thread's SystemExit did not end the launch")
    then = out.copy()
    time.sleep(0.1)
    if threading.active_count() != before or not numpy.array_equal(out, then):
        raise AssertionError("a thread's SystemExit left %d threads running"
                             % (threading.active_count() - before))
    return ("%d launches, each stopped in %.1f to %.1f s, no thread left, the arrays still; "
            "a thread's exit stops the others" % (len(took), min(took), max(took)))


@check("pdb: a conditional breakpoint stops one GPU thread")
def check_pdb():
    # Line numbers matter: the breakpoints below are set at lines 12 and 23,
    # fill's store and block_sum's fold.
    script = textwrap.dedent('''
        import sys
        import numpy
        sys.path.insert(0, %r)
        import hybridizer
        from hybridizer import shared, syncthreads, threadIdx


        def fill(n, out):
            i = threadIdx.x
            if i < n:
                out[i] = 2.0 * i


        def block_sum(a, out):
            buf = shared(numpy.float64, 8)
            i = threadIdx.x
            buf[i] = a[i]
            syncthreads()
            s = 4
            while s > 0:
                if i < s:
                    buf[i] = buf[i] + buf[i + s]
                syncthreads()
                s = s // 2
            if i == 0:
                out[0] = buf[0]


        hybridizer.init("python")
        START
        out = numpy.zeros(8)
        hybridizer.launch(hybridizer.compile(hybridizer.processfunction(fill)),
                          1, 1, 1, 8, 1, 1, 0, 0, 8, out)
        hybridizer.launch(hybridizer.compile(hybridizer.processfunction(block_sum)),
                          1, 1, 1, 8, 1, 1, 0, 0, numpy.arange(8.0), out)
        print("sum", out[0])
    ''' % SRC)

    def session(start, commands, cli):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "debugged.py")
            with open(path, "w") as f:
                f.write(script.replace("START", start))
            argv = [sys.executable] + (["-m", "pdb"] if cli else []) + [path]
            proc = subprocess.run(argv, input=commands.encode(), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=120)
        text = proc.stdout.decode("utf-8", "replace")
        return text, [line[len("(Pdb) "):] for line in text.splitlines()
                      if line.startswith("(Pdb) (")]

    both = ("b 12, threadIdx.x == 5\nb 23, threadIdx.x == 1\nc\np (threadIdx.x, i)\nc\n"
            "p (threadIdx.x, s)\nc\np (threadIdx.x, s)\nclear\ny\nc\nq\n")
    if sys.version_info < (3, 14):
        text, stops = session("pass", both, cli=True)
        how = "python -m pdb"
    else:
        # From 3.14, python -m pdb traces the thread it starts on only (its
        # sys.monitoring backend), which is not where a kernel with a barrier
        # runs; the settrace backend traces every thread the kernel runs on.
        text, stops = session('import pdb; pdb.Pdb(backend="settrace").set_trace()', both, cli=False)
        how = "pdb.Pdb(backend=\"settrace\")"
    if stops != ["(5, 5)", "(1, 4)", "(1, 2)"] or "sum 28.0" not in text:
        raise AssertionError("%s said:\n%s" % (how, text))
    if sys.version_info >= (3, 14):
        # A kernel with no barrier runs on the calling thread, which -m pdb traces.
        text, stops = session("pass", "b 12, threadIdx.x == 5\nc\np (threadIdx.x, i)\nclear\ny\nc\nq\n",
                              cli=True)
        if stops != ["(5, 5)"] or "sum 28.0" not in text:
            raise AssertionError("python -m pdb said:\n%s" % text)
        how += "; python -m pdb in the loop"
    return "%s: thread 5 of a loop, then thread 1 of a block at s=4 and s=2" % how


def main():
    # A deadlock is a failure, not a hang.
    faulthandler.dump_traceback_later(600, exit=True)
    print("hybridizer", hybridizer.__file__)
    print("python backend:", hybridizer.init("python"), " GPU here:", gpu())
    print()
    for name, fn in CHECKS:
        sys.stdout.write("%-64s " % name)
        sys.stdout.flush()
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001
            print("FAIL")
            print("    %s: %s" % (type(exc).__name__, exc))
            traceback.print_exc()
            FAILURES.append(name)
            continue
        print("ok" if out is None else "ok  %s" % (out,))
    print()
    print("%d of %d checks pass" % (len(CHECKS) - len(FAILURES), len(CHECKS)))
    return len(FAILURES)


if __name__ == "__main__":
    sys.exit(main())
