# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""End-to-end check of the whole pipeline, on a real GPU.

processfunction -> cudajitcode -> ptxlinkcode -> launch, then the numbers the
device wrote back are compared against a CPU reference, element by element.

Two kernels, both taken from the project's own samples:

  saxpy       one statement: intrinsics, a strided while loop, subscripts.
  mandelbrot  notebooks/samples/mandelbrot.ipynb, verbatim. Pulls in a device
              function call, hybpython::complex, .real/.imag attribute access
              (the conststr path), for/range, if/return with mixed return
              types, and nested while loops over 2D intrinsics.

Needs a CUDA device and the built extension on sys.path. See in_container.sh.
Exit code is the number of failed stages; pass --dump to print the generated
CUDA for each kernel.
"""
import os
import re
import subprocess
import sys
import traceback

import numpy
from numpy.typing import NDArray

import hybridizer
from hybridizer import (atomic_add, blockDim, blockIdx, gridDim, shared,
                     syncthreads, threadIdx)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "fixtures"))  # _compile_elsewhere
FAILURES = []
# The backend the stages run on: the one hybridizer.init() picks, which
# HYBRIDIZER_BACKEND chooses. Set by main().
BACKEND = None


def stage(name):
    def wrap(fn):
        def run(*a, **kw):
            sys.stdout.write("%-36s " % name)
            sys.stdout.flush()
            try:
                out = fn(*a, **kw)
            except Exception as exc:  # noqa: BLE001
                print("FAIL")
                print("    %s: %s" % (type(exc).__name__, exc))
                traceback.print_exc()
                FAILURES.append(name)
                return None
            print("ok" if out is None else "ok  %s" % (out,))
            return out

        return run

    return wrap


# --------------------------------------------------------------------------
# The intrinsics come from hybridizer, imported above. They used to be written
# out here and again in coverage.py -- two copies of a convention that needs
# two attributes per name, documented nowhere, and that segfaulted the
# interpreter when only one of them was set.
# --------------------------------------------------------------------------


class hybridkernel(object):
    """The decorator from the notebook, minus the __getitem__ sugar."""

    def __init__(self, func):
        self.hc = hybridizer.processfunction(func)
        self.source = self.hc["source"]
        self.hc = hybridizer.compile(self.hc)
        # PTX under CUDA, a code object (bytes) under HIP, nothing under python.
        self.ptx = self.hc.get("intermediate", "")

    def launch(self, grid, block, *args, **launchoptions):
        self.hc = hybridizer.launch(
            self.hc, grid[0], grid[1], 1, block[0], block[1], 1, 0, 0, *args,
            **launchoptions
        )

    def __str__(self):
        return "%d chars of source, %d of %s" % (
            len(self.source), len(self.ptx), INTERMEDIATE.get(BACKEND, "code object"))


# --------------------------------------------------------------------------
# kernel 1: saxpy
# --------------------------------------------------------------------------


def saxpy(n, a, x, y):
    i = threadIdx.x + blockDim.x * blockIdx.x
    while i < n:
        y[i] = a * x[i] + y[i]
        i += blockDim.x * gridDim.x


@stage("saxpy: transcode + jit + link")
def build_saxpy():
    return hybridkernel(saxpy)


@stage("saxpy: launch and verify")
def run_saxpy(k):
    n = 1 << 16
    a = 3.5
    x = numpy.arange(n, dtype=numpy.float64) * 0.25
    y = numpy.arange(n, dtype=numpy.float64)
    expected = a * x + y

    # Fewer threads than elements on purpose, so the strided while loop has
    # to go round more than once.
    k.launch((64, 1), (128, 1), n, a, x, y)

    bad = int(numpy.count_nonzero(~numpy.isclose(y, expected)))
    if bad:
        raise AssertionError(
            "%d of %d wrong; got %s want %s" % (bad, n, y[:4], expected[:4])
        )
    return "%d elements, max |err| %.3g" % (
        n,
        float(numpy.max(numpy.abs(y - expected))),
    )


@stage("saxpy: compiled from another module")
def run_saxpy_elsewhere():
    # The same kernel, but processfunction is called from _compile_elsewhere,
    # which imports none of saxpy's names. The transcoder has to resolve
    # threadIdx and friends against saxpy's own module, not its caller's.
    from _compile_elsewhere import compile_kernel

    hc, cuda = compile_kernel(saxpy)
    if "get_attribute" in cuda:
        raise AssertionError("intrinsics resolved against the caller's globals")
    n = 1 << 12
    x = numpy.arange(n, dtype=numpy.float64)
    y = numpy.ones(n, dtype=numpy.float64)
    hybridizer.launch(hc, 8, 1, 1, 128, 1, 1, 0, 0, n, 2.0, x, y)
    if not numpy.array_equal(y, 2.0 * x + 1.0):
        raise AssertionError("wrong result")
    return "%d elements" % n


def saxpy_typed(n: int, a: float, x, y):
    # Annotated scalars are C++ int and double rather than boxed values, so
    # `n // 2` and the like compile. They also have to be passable at launch.
    i = threadIdx.x + blockDim.x * blockIdx.x
    while i < n // 1:
        y[i] = a * x[i] + y[i]
        i += blockDim.x * gridDim.x


@stage("saxpy: annotated n: int, a: float")
def run_saxpy_typed():
    k = hybridkernel(saxpy_typed)
    if "int n" not in k.source or "double a" not in k.source:
        raise AssertionError("annotations did not type the parameters")
    n = 1 << 12
    x = numpy.arange(n, dtype=numpy.float64)
    y = numpy.ones(n, dtype=numpy.float64)
    k.launch((8, 1), (128, 1), n, 2.0, x, y)
    if not numpy.array_equal(y, 2.0 * x + 1.0):
        raise AssertionError("wrong result")
    return "%d elements" % n


# --------------------------------------------------------------------------
# kernel 2: a block-wide barrier
# --------------------------------------------------------------------------


def reverse_in_block(n, a):
    # Every thread writes its own index, then the block waits, then every
    # thread reads the cell its opposite number wrote. Without the barrier the
    # second half is a race -- the exchange crosses warps, since thread 0 reads
    # what thread 255 wrote.
    i = threadIdx.x
    a[i] = i
    syncthreads()
    a[n + i] = a[n - 1 - i]


@stage("barrier: transcode + jit + link")
def build_barrier():
    k = hybridkernel(reverse_in_block)
    # The barrier has to be in the generated CUDA, not merely in the source.
    # A call that reached NVRTC as an empty device function would still give
    # the right answer here most of the time, and would be no barrier at all.
    if "__syncthreads" not in k.source:
        raise AssertionError("no __syncthreads in the generated CUDA")
    return k


@stage("barrier: launch and verify")
def run_barrier(k):
    n = 256
    a = numpy.full(2 * n, -1.0, dtype=numpy.float64)

    k.launch((1, 1), (n, 1), n, a)

    expected = numpy.concatenate([
        numpy.arange(n, dtype=numpy.float64),
        numpy.arange(n - 1, -1, -1, dtype=numpy.float64),
    ])
    bad = int(numpy.count_nonzero(a != expected))
    if bad:
        raise AssertionError("%d of %d wrong; got %s want %s"
                             % (bad, 2 * n, a[:4], expected[:4]))
    return "%d threads, %d cells exchanged across warps" % (n, n)


# --------------------------------------------------------------------------
# kernel 3: a block-wide reduction through shared memory
# --------------------------------------------------------------------------


def block_sum(n, a, out):
    # The kernel shared memory exists for. Every thread loads one element, the
    # block waits, and then half the threads fold the upper half into the lower
    # one until a single value is left -- which needs the barrier inside the
    # loop and a buffer every thread can see.
    buf = shared(numpy.float64, 256)
    i = threadIdx.x
    buf[i] = a[i]
    syncthreads()

    s = 128
    while s > 0:
        if i < s:
            buf[i] = buf[i] + buf[i + s]
        # Outside the if: every thread in the block has to reach it.
        syncthreads()
        s = s // 2

    if i == 0:
        out[0] = buf[0]


@stage("reduction: transcode + jit + link")
def build_reduction():
    k = hybridkernel(block_sum)
    # Both halves have to be in the generated CUDA. A missing __shared__ would
    # leave each thread with its own copy and the answer would be a[0]; a
    # missing barrier would race.
    for needle in (SHARED.get(BACKEND, "__shared__"), "__syncthreads"):
        if needle not in k.source:
            raise AssertionError("no %s in the generated source" % needle)
    return k


@stage("reduction: launch and verify")
def run_reduction(k):
    n = 256
    a = numpy.arange(n, dtype=numpy.float64)
    out = numpy.full(4, -999.0, dtype=numpy.float64)

    k.launch((1, 1), (n, 1), n, a, out)

    expected = float(a.sum())
    if out[0] != expected:
        raise AssertionError("got %r want %r" % (out[0], expected))
    return "%d elements folded to %.0f in one block" % (n, out[0])


# --------------------------------------------------------------------------
# kernel 4: mandelbrot, verbatim from the notebook
# --------------------------------------------------------------------------


def niter(maxiter, x, y):
    z = complex(0, 0)
    # back to [-2..2]^2 from a 512*512 image
    c = complex(x - 256.0, y - 256.0) / 128.0
    for n in range(maxiter):
        # early exit when the value is above 2 in norm.
        if (z.real * z.real + z.imag * z.imag) > 4.0:
            return n
        z = z * z + c
    return maxiter


def mandelbrot(maxiter, sizex, sizey, pixels):
    y = threadIdx.y + blockDim.y * blockIdx.y
    while y < sizey:
        x = threadIdx.x + blockDim.x * blockIdx.x
        while x < sizex:
            pixels[x + y * sizex] = niter(maxiter, x, y)
            x += blockDim.x * gridDim.x
        y += blockDim.y * gridDim.y


def mandelbrot_reference(maxiter, sizex, sizey):
    """The same arithmetic, vectorized, in the same precision.

    Escape is tested before the update, exactly as niter does, so the counts
    have to match bit for bit and not merely approximately.
    """
    xs = numpy.arange(sizex, dtype=numpy.float64)
    ys = numpy.arange(sizey, dtype=numpy.float64)
    cx, cy = numpy.meshgrid(xs, ys)  # [y][x]
    c = ((cx - 256.0) + 1j * (cy - 256.0)) / 128.0
    z = numpy.zeros_like(c)
    out = numpy.full(c.shape, maxiter, dtype=numpy.float64)
    done = numpy.zeros(c.shape, dtype=bool)
    for n in range(maxiter):
        escaped = (~done) & ((z.real * z.real + z.imag * z.imag) > 4.0)
        out[escaped] = n
        done |= escaped
        z = numpy.where(done, z, z * z + c)
    return out.reshape(-1)  # the kernel indexes x + y*sizex, i.e. row-major


@stage("mandelbrot: transcode + jit + link")
def build_mandelbrot():
    return hybridkernel(mandelbrot)


@stage("mandelbrot: launch and verify")
def run_mandelbrot(k):
    maxiter, sizex, sizey = 32, 512, 512
    pixels = numpy.zeros(sizex * sizey, dtype=numpy.float64)

    k.launch((16, 16), (16, 16), maxiter, sizex, sizey, pixels)

    expected = mandelbrot_reference(maxiter, sizex, sizey)
    bad = numpy.nonzero(pixels != expected)[0]
    if bad.size:
        i = int(bad[0])
        raise AssertionError(
            "%d of %d pixels wrong; first at %d (x=%d,y=%d): got %s want %s"
            % (bad.size, pixels.size, i, i % sizex, i // sizex, pixels[i], expected[i])
        )
    inside = int(numpy.count_nonzero(pixels == maxiter))
    if inside == 0 or inside == pixels.size:
        raise AssertionError("degenerate image: %d of %d inside the set"
                             % (inside, pixels.size))
    return "%d pixels exact, %d inside the set" % (pixels.size, inside)


# --------------------------------------------------------------------------
# kernel 5: atomics, which only mean anything under contention
#
# coverage.py launches one thread, so it can only prove the value and the
# per-dtype path. These two stages are the ones that prove indivisibility: the
# first has 1024 threads adding into 8 cells, the second has 1024 threads each
# taking the old value as a slot number and every slot having to come back
# claimed exactly once.
# --------------------------------------------------------------------------


def histogram(n, values, counts, totals):
    k = threadIdx.x + blockDim.x * blockIdx.x
    if k < n:
        b = int(values[k])
        # Two dtypes on purpose. totals is float64, where CUDA has an
        # atomicAdd of its own; counts is int16, where it has none and the
        # word containing the cell is compare-and-swapped instead. A
        # read-modify-write would lose increments in both.
        atomic_add(totals, b, 1.0)
        atomic_add(counts, b, 1.0)


@stage("atomics: transcode + jit + link")
def build_atomics():
    k = hybridkernel(histogram)
    if "atomic_add" not in k.source:
        raise AssertionError("no atomic_add in the generated CUDA")
    return k


@stage("atomics: launch and verify")
def run_atomics(k):
    n = 1024
    bins = 8
    values = (numpy.arange(n, dtype=numpy.int64) % bins).astype(numpy.float64)
    counts = numpy.zeros(bins, dtype=numpy.int16)
    totals = numpy.zeros(bins, dtype=wide_float())

    k.launch((4, 1), (256, 1), n, values, counts, totals)

    want = n // bins
    for b in range(bins):
        if int(counts[b]) != want:
            raise AssertionError(
                "int16 bin %d: %d increments of %d survived"
                % (b, int(counts[b]), want))
        if totals[b] != float(want):
            raise AssertionError(
                "%s bin %d: %r want %r" % (totals.dtype, b, totals[b], float(want)))
    return "%d threads, %d bins, every increment survived in int16 and %s%s" % (
        n, bins, totals.dtype, float64_refused(k, n, values, counts, bins))


def claim_a_slot(n, counter, slots):
    k = threadIdx.x + blockDim.x * blockIdx.x
    if k < n:
        # The old value is the whole point: every thread has to come away with
        # a different one, which is how a kernel appends to a list.
        s = int(atomic_add(counter, 0, 1.0))
        slots[s] = slots[s] + 1.0


@stage("atomics: the old value, under contention")
def run_claim(k):
    n = 1024
    counter = numpy.zeros(1, dtype=wide_float())
    slots = numpy.zeros(n, dtype=numpy.float64)

    k.launch((4, 1), (256, 1), n, counter, slots)

    if counter[0] != float(n):
        raise AssertionError("counter %r want %r" % (counter[0], float(n)))
    claimed = int((slots == 1.0).sum())
    if claimed != n:
        twice = int((slots > 1.0).sum())
        never = int((slots == 0.0).sum())
        raise AssertionError(
            "%d slots claimed once, %d claimed twice, %d never" %
            (claimed, twice, never))
    return "%d slots, each claimed exactly once" % n


@stage("atomics: claim kernel transcode + jit + link")
def build_claim():
    return hybridkernel(claim_a_slot)


# --------------------------------------------------------------------------
# the architecture the PTX was built for
#
# NVRTC was called with no --gpu-architecture, so it used its own default:
# .target sm_52 under CUDA 12.6 and sm_75 under CUDA 13.0, on an sm_86 card.
# The PTX ran anyway, because the driver JITs it at load, which is why nobody
# noticed -- what it cost was every decision hybpython.cuh makes about the
# architecture it is being compiled for, atomicAdd(double*) among them.
#
# This is the regression test. A target that drifts back to the toolkit's
# default fails here rather than turning up as a kernel that is quietly 500
# times slower.
# --------------------------------------------------------------------------


def device_capability():
    """sm_NN for the first device, from nvidia-smi, or None."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.STDOUT).decode("utf-8", "replace")
    except (OSError, subprocess.CalledProcessError):
        return None
    m = re.search(r"(\d+)\.(\d+)", out)
    return "sm_%s%s" % (m.group(1), m.group(2)) if m else None


@stage("ptx target: the GPU in this machine")
def check_ptx_target(k):
    m = re.search(r"^\.target\s+(\S+)", k.ptx, re.MULTILINE)
    if m is None:
        raise AssertionError("no .target directive in the generated PTX")
    target = m.group(1)

    want = device_capability()
    if want is None:
        return "%s; nvidia-smi said nothing, so nothing to compare it with" % target
    if target != want:
        raise AssertionError(
            "PTX built for %s, device is %s -- NVRTC is being given the wrong "
            "architecture, or none" % (target, want))
    return "%s, which is what the device reports" % target


# --------------------------------------------------------------------------
# Integers are 64 bits wide, all the way through.
#
# They were not: a dynamically typed integer was operated on and compared as a
# C++ int, and the transcoder typed pylong * pylong as int, so an int64 array
# added to another came back with its high 32 bits gone and `i < n` was wrong
# for any n past 2**32. Nothing failed -- the numbers were just different.
# --------------------------------------------------------------------------


def wide_add(n, a, b, c):
    i = threadIdx.x + blockDim.x * blockIdx.x
    if i < n:
        c[i] = a[i] + b[i]


def wide_literals(n, out, flags):
    i = threadIdx.x
    if i == 0:
        out[0] = 100000 * 100000
        j = 2000000000
        j = j + j
        out[1] = j
        out[2] = n * n
    if i < n:
        flags[i] = 1


@stage("integers: 64 bits in arrays, literals and compares")
def run_wide_integers():
    k = hybridkernel(wide_add)
    a = numpy.array([2 ** 40, 5, -2 ** 35, 2 ** 31], dtype=numpy.int64)
    b = numpy.array([1, 2 ** 33, 1, 2 ** 31], dtype=numpy.int64)
    c = numpy.zeros(4, dtype=numpy.int64)
    k.launch((1, 1), (4, 1), 4, a, b, c)
    if not numpy.array_equal(c, a + b):
        raise AssertionError("int64 a + b gave %s, numpy gives %s" % (c, a + b))

    k = hybridkernel(wide_literals)
    out = numpy.zeros(3, dtype=numpy.int64)
    flags = numpy.zeros(64, dtype=numpy.int32)
    n = 2 ** 32 + 10
    k.launch((1, 1), (64, 1), n, out, flags)
    expected = [10 ** 10, 4 * 10 ** 9, n * n - 2 ** 64]
    # n * n is past 2**64, and wraps as the int64 it is stored in does.
    if list(out) != expected:
        raise AssertionError("literal arithmetic gave %s" % (out,))
    if int(flags.sum()) != 64:
        raise AssertionError("i < 2**32 + 10 held for %d of 64 threads" % int(flags.sum()))

    # A list goes out as 64-bit integers and has to come home as such,
    # touched or not.
    def touch(n, l):
        if threadIdx.x == 0:
            l[0] = l[0] + 1

    k = hybridkernel(touch)
    values = [1, 2 ** 40, -5]
    k.launch((1, 1), (1, 1), 1, values)
    if values != [2, 2 ** 40, -5]:
        raise AssertionError("a list came back as %s" % (values,))
    return "int64 sums, 2**32 compares and a list all intact"


# --------------------------------------------------------------------------
# Misuse raises; it does not end the interpreter.
#
# Every one of these was a segfault: launch read its arguments, the kernel
# dict and the linked image without checking that any of them was there.
# --------------------------------------------------------------------------


@stage("misuse: an exception, not a segfault")
def run_misuse():
    def fill(n, out):
        i = threadIdx.x
        if i < n:
            out[i] = i

    hc = hybridizer.processfunction(fill)
    out = numpy.zeros(4)
    attempts = [
        ("compile of a non-dict", lambda: hybridizer.compile(42)),
        ("compile of an empty dict", lambda: hybridizer.compile({})),
        ("launch with no arguments", lambda: hybridizer.launch()),
        ("launch of a non-kernel", lambda: hybridizer.launch(42, 1, 1, 1, 1, 1, 1, 0, 0)),
        ("launch before compile", lambda: hybridizer.launch(dict(hc), 1, 1, 1, 4, 1, 1, 0, 0, 4, out)),
    ]
    if BACKEND == "cuda":  # the two steps compile is made of, each on its own
        attempts += [("ptxlinkcode before cudajitcode", lambda: hybridizer.cuda.ptxlinkcode(dict(hc))),
                     ("launch before ptxlinkcode", lambda: hybridizer.launch(
                         hybridizer.cuda.cudajitcode(dict(hc)), 1, 1, 1, 4, 1, 1, 0, 0, 4, out))]
    linked = hybridizer.compile(dict(hc))
    attempts += [
        ("launch with an argument missing",
         lambda: hybridizer.launch(linked, 1, 1, 1, 4, 1, 1, 0, 0, 4)),
        ("launch with an argument too many",
         lambda: hybridizer.launch(linked, 1, 1, 1, 4, 1, 1, 0, 0, 4, out, 1)),
        ("launch with a grid that is not a number",
         lambda: hybridizer.launch(linked, "a", 1, 1, 4, 1, 1, 0, 0, 4, out)),
        ("launch with a big-endian array",
         lambda: hybridizer.launch(linked, 1, 1, 1, 4, 1, 1, 0, 0, 4,
                                   numpy.zeros(4, dtype=">f8"))),
    ]
    for name, attempt in attempts:
        try:
            attempt()
        except (RuntimeError, TypeError, ValueError):
            continue
        raise AssertionError("%s was accepted" % name)

    # And the kernel still launches after all of that.
    hybridizer.launch(linked, 1, 1, 1, 4, 1, 1, 0, 0, 4, out)
    if list(out) != [0.0, 1.0, 2.0, 3.0]:
        raise AssertionError("after the refusals the kernel wrote %s" % (out,))
    return "%d misuses refused" % len(attempts)


# --------------------------------------------------------------------------
# A launch gives back what it took.
#
# The module was loaded on every launch and never unloaded, and the linker
# was never destroyed. Device memory is the easy one to measure.
# --------------------------------------------------------------------------


def device_memory_used():
    """MiB in use on the device, from the backend's own runtime; None under
    python, which has none. It was read from nvidia-smi, so on any other GPU
    the stage measured nothing and passed."""
    if BACKEND == "python":
        return None
    free, total = hybridizer._hybridizer._memory_info()
    return (total - free) // (1 << 20)


@stage("leaks: 2000 launches hold no device memory")
def run_leaks(k):
    n = 256
    x = numpy.ones(n)
    y = numpy.ones(n)
    k.launch((1, 1), (n, 1), n, 2.0, x, y)
    before = device_memory_used()
    for _ in range(2000):
        k.launch((1, 1), (n, 1), n, 2.0, x, y)
    grown = device_memory_used() - before
    # It was 20 MiB over 2000 launches. Other processes share the device, so
    # this allows for some of their noise and still catches that.
    if grown > 8:
        raise AssertionError("device memory grew by %d MiB over 2000 launches" % grown)
    return "%+d MiB over 2000 launches" % grown


# --------------------------------------------------------------------------
# numpy's scalars and ndarray's subclasses are arguments like any other.
#
# The marshaller knew types by their exact name, so numpy.int64(n) -- which is
# what a.shape arithmetic, a.sum() and numpy.argmax all hand back -- was
# refused where the literal n was taken, and so was any subclass of ndarray.
# --------------------------------------------------------------------------


def scaled_fill(n, s, out):
    i = threadIdx.x
    if i < n:
        out[i] = s


def scaled_fill_typed(n: int, s: float, out):
    i = threadIdx.x
    if i < n:
        out[i] = s


@stage("arguments: numpy scalars and ndarray subclasses")
def run_numpy_arguments():
    class Tagged(numpy.ndarray):
        pass

    counts = (numpy.int64(8), numpy.int32(8), numpy.uint8(8), numpy.intp(8),
              numpy.array(8))
    values = (numpy.float64(1.5), numpy.float32(1.5), numpy.int16(3),
              numpy.bool_(True), numpy.array(2.5))
    tried = 0
    for kernel in (hybridkernel(scaled_fill), hybridkernel(scaled_fill_typed)):
        typed = kernel is not None and "int n" in kernel.source
        for n in counts:
            for s in values:
                if typed and isinstance(s, numpy.bool_):
                    # `s: float` takes a number; True is not one it accepts
                    # as a literal either.
                    continue
                out = numpy.zeros(16).view(Tagged)
                kernel.launch((1, 1), (16, 1), n, s, out)
                want = [float(s)] * 8 + [0.0] * 8
                if list(out) != want:
                    raise AssertionError("n=%r s=%r gave %s" % (n, s, list(out)))
                tried += 1
    return "%d combinations, each into an ndarray subclass" % tried


# --------------------------------------------------------------------------
# raise and assert reach Python, and the context survives them.
#
# Both were a trap: the launch failed with CUDA_ERROR_LAUNCH_FAILED and every
# compile and launch after it failed too, until the process was restarted. A
# raise now leaves a code behind and returns; launch reads it and raises the
# exception the kernel named.
# --------------------------------------------------------------------------


class HomeMadeError(Exception):
    pass


def checked_half(x):
    if x < 0:
        raise ValueError("negative")
    return x * 0.5


def raising(mode, out):
    i = threadIdx.x
    if mode == 1:
        if i == 3:
            raise IndexError("thread three")
    if mode == 2:
        assert i < 2, "too many threads"
    if mode == 3:
        out[i] = checked_half(i - 100)
    if mode == 4:
        if i == 0:
            raise HomeMadeError("mine")
    if mode == 5:
        if i == 0:
            raise KeyError
    out[i] = 1.0


@stage("raise: a Python exception, and the context survives")
def run_raise():
    k = hybridkernel(raising)
    first = raising.__code__.co_firstlineno
    expected = {
        1: (IndexError, "thread three", "raising", first + 4),
        2: (AssertionError, "too many threads", "raising", first + 6),
        3: (ValueError, "negative", "checked_half", checked_half.__code__.co_firstlineno + 2),
        4: (RuntimeError, "HomeMadeError: mine", "raising", first + 11),
        5: (KeyError, "", "raising", first + 14),
    }
    out = numpy.zeros(8)
    # Twice round: the module stays loaded, so a code left behind by one
    # launch would be read as the next one's.
    for _ in range(2):
        out[:] = 0.0
        k.launch((1, 1), (8, 1), 0, out)
        if not (out == 1.0).all():
            raise AssertionError("with nothing raised the kernel wrote %s" % (out,))
        for mode in sorted(expected):
            kind, message, where, line = expected[mode]
            try:
                k.launch((1, 1), (8, 1), mode, out)
            except Exception as exc:  # noqa: BLE001
                text = str(exc)
                if type(exc) is not kind:
                    raise AssertionError("mode %d raised %s: %s" % (mode, type(exc).__name__, text))
                for part in (message, "in %s," % where, "line %d" % line):
                    if part not in text:
                        raise AssertionError("mode %d: %r is not in %r" % (mode, part, text))
            else:
                raise AssertionError("mode %d raised nothing" % mode)

    # The threads that did not raise carried on: mode 1 stops thread 3 only.
    out[:] = 0.0
    try:
        k.launch((1, 1), (8, 1), 1, out)
    except IndexError:
        pass
    if list(out) != [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]:
        raise AssertionError("around the raise the kernel wrote %s" % (out,))

    # And the device still compiles and runs something else.
    other = hybridkernel(scaled_fill)
    other.launch((1, 1), (8, 1), 8, 3.0, out)
    if not (out == 3.0).all():
        raise AssertionError("after the raises another kernel wrote %s" % (out,))
    return "5 exceptions by type, message, function and line, twice over"


# --------------------------------------------------------------------------
# An index is Python's: negative counts from the end, outside is IndexError.
#
# There was no check at all. out[-1] wrote the cell in front of the array and
# out[n + 3] the ones behind it, and an array is the caller's own memory,
# mapped rather than copied. The arrays below are views into a larger one, so
# what a stray write would have hit is there to be looked at.
# --------------------------------------------------------------------------


def from_the_end(n, a, m, l, out):
    i = threadIdx.x
    if i < n:
        out[i] = a[-(i + 1)]
    if i == 0:
        m[-1, -1] = 5.0
        m[0, -2] = m[-1, -1] + 1.0
        a[-n] = l[-1]


def outside(mode, n, a, m, l, out):
    i = threadIdx.x
    if mode == 1:
        a[i + n] = 1.0
    if mode == 2:
        if i == 0:
            a[-n - 1] = 1.0
    if mode == 3:
        if i == 0:
            m[1, n] = 1.0
    if mode == 4:
        if i == 0:
            m[-4, 0] = 1.0
    if mode == 5:
        if i == 0:
            out[0] = a[n + 5] + 1.0
    if mode == 6:
        if i == 0:
            out[0] = l[3]
    if mode == 7:
        if i == 0:
            atomic_add(a, n, 1.0)
    if i < n:
        out[i] = 2.0


@stage("indices: negative from the end, outside is IndexError")
def run_indices():
    n = 8
    land = numpy.zeros(3 * n)
    a = land[n:2 * n]
    a[:] = numpy.arange(float(n))
    field = numpy.zeros((5, 6))
    m = field[1:4, 1:5]
    out = numpy.zeros(n)

    k = hybridkernel(from_the_end)
    k.launch((1, 1), (n, 1), n, a, m, [1, 2, 9], out)
    if list(out) != here("from_the_end", [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0], LOCKSTEP):
        raise AssertionError("a[-(i + 1)] read %s" % (out,))
    if (a[0] != 9.0) or (m[2, 3] != 5.0) or (m[0, 2] != 6.0) or (field.sum() != 11.0):
        raise AssertionError("negative indices wrote a[0]=%s and %s" % (a[0], field.tolist()))

    expected = {
        1: "axis 0 of an array",
        2: "axis 0 of an array",
        3: "axis 1 of an array",
        4: "axis 0 of an array",
        5: "axis 0 of an array",
        6: "list index out of range",
        7: "axis 0 of an array",
    }
    k = hybridkernel(outside)
    a[:] = 0.0
    field[:] = 0.0
    for _ in range(2):
        for mode in sorted(expected):
            out[:] = -1.0
            try:
                k.launch((1, 1), (n, 1), mode, n, a, m, [1, 2, 3], out)
            except IndexError as exc:
                for part in (expected[mode], "in kernel outside"):
                    if part not in str(exc):
                        raise AssertionError("mode %d: %r is not in %r" % (mode, part, str(exc)))
            else:
                raise AssertionError("mode %d raised nothing" % mode)
            # Nothing was written anywhere it should not have been, and the
            # threads went on to the end: a read outside gives a zero.
            if land.any() or field.any():
                raise AssertionError("mode %d wrote outside: %s %s" % (mode, land, field.tolist()))
            want = here("index outside", 2.0, [-1.0] * 8 if mode == 1 else [-1.0] + [2.0] * 7)
            if not (out == want).all():
                raise AssertionError("mode %d left out as %s" % (mode, out))
        out[:] = 0.0
        k.launch((1, 1), (n, 1), 0, n, a, m, [1, 2, 3], out)
        if not (out == 2.0).all():
            raise AssertionError("with every index inside the kernel wrote %s" % (out,))

    # Compiled without the check, an index inside still works and a negative
    # one still counts from the end; the flag is recorded in the kernel.
    hc = hybridizer.compile(hybridizer.processfunction(from_the_end), boundscheck=False)
    if hc.get("boundscheck") is not False:
        raise AssertionError("compile(hc, boundscheck=False) recorded %r" % (hc.get("boundscheck"),))
    # compile() both compiled and linked it.
    a[:] = numpy.arange(float(n))
    out[:] = 0.0
    hybridizer.launch(hc, 1, 1, 1, n, 1, 1, 0, 0, n, a, m, [1, 2, 9], out)
    if list(out) != here("from_the_end", [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0], LOCKSTEP):
        raise AssertionError("without the check a[-(i + 1)] read %s" % (out,))
    if hybridkernel(from_the_end).hc.get("boundscheck") is not True:
        raise AssertionError("the check is not on by default")
    return "negative on one axis, two and a list; 7 ways outside, nothing written"


# --------------------------------------------------------------------------
# The module stays loaded between launches, and never outlives its context.
#
# Unloading it on every launch stopped the leak and cost 1.3 ms a launch. It
# is cached in the kernel dict now; a second initcuda makes a new context, in
# which the cached handle means nothing, so the launch after it has to reload
# rather than use it.
# --------------------------------------------------------------------------
# arrays="copy": the same answers as arrays="map", from device memory.
#
# Mapped host memory is read across the bus, which a kernel that returns to
# the same cells from far away pays for on every read. Copying is the other
# choice, and what it must not change is what the caller sees -- above all for
# two arguments that are views of one array, which copied one at a time would
# each come back over the other's results.
# --------------------------------------------------------------------------


def write_both(n: int, a, b):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        a[k] = k + 1.0
        b[k] = -(k + 1.0)


def add_into(n: int, a, b):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        b[k] = a[k] + 1.0
        a[k] = -1.0


def raise_after_writing(n: int, out):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        out[k] = 7.0
        if k == 5:
            raise ValueError("five")


SHARED_VIEWS = (
    ("a[::2], a[1::2]", lambda a: (a[::2], a[1::2])),
    ("a[1::2], a[::2]", lambda a: (a[1::2], a[::2])),
    ("a[:h], a[h:]", lambda a: (a[: a.size // 2], a[a.size // 2:])),
    ("a[h:], a[:h]", lambda a: (a[a.size // 2:], a[: a.size // 2])),
    ("two columns", lambda a: (a.reshape(-1, 2)[:, 0], a.reshape(-1, 2)[:, 1])),
    ("reversed and interleaved", lambda a: (a[::-1][::2], a[::-1][1::2])),
    ("rows of a transpose", lambda a: (a.reshape(2, -1).T[:, 0], a.reshape(2, -1).T[:, 1])),
)


@stage("arrays: copied or mapped, views of one array agree")
def run_array_modes():
    k = hybridkernel(write_both)
    tried = 0
    for mode in ("map", "copy"):
        # Past a page and past a megabyte, so that the views cross both.
        for size in (2000, (1 << 17) + 2):
            for label, views in SHARED_VIEWS:
                base = numpy.zeros(size)
                want = numpy.zeros(size)
                va, vb = views(base)
                wa, wb = views(want)
                n = min(va.size, vb.size)
                wa[:n] = numpy.arange(1, n + 1)
                wb[:n] = -numpy.arange(1, n + 1)
                k.launch(((n + 255) // 256, 1), (256, 1), n, va, vb, arrays=mode)
                if not numpy.array_equal(base, want):
                    raise AssertionError("arrays=%r, %s, size %d: %d cells differ"
                                         % (mode, label, size, int((base != want).sum())))
                tried += 1

    # The same array twice is one array, in either mode.
    for mode in ("map", "copy"):
        a = numpy.zeros(300)
        k.launch((2, 1), (256, 1), 300, a, a, arrays=mode)
        if not numpy.array_equal(a, -numpy.arange(1.0, 301.0)):
            raise AssertionError("arrays=%r: one array passed twice came back as %s"
                                 % (mode, a[:4]))

    # A read-only array is an input: copied in, not copied back. What the
    # kernel wrote into it stays on the device, and the writable one beside
    # it comes home.
    k2 = hybridkernel(add_into)
    a = numpy.arange(300.0)
    a.flags.writeable = False
    b = numpy.zeros(300)
    k2.launch((2, 1), (256, 1), 300, a, b, arrays="copy")
    if not numpy.array_equal(a, numpy.arange(300.0)):
        raise AssertionError("a read-only array was written back: %s" % (a[:4],))
    if not numpy.array_equal(b, numpy.arange(300.0) + 1.0):
        raise AssertionError("the writable array beside a read-only one: %s" % (b[:4],))

    # Other dtypes go through the same path.
    k3 = hybridkernel(add_into)
    src = numpy.arange(300, dtype=numpy.float32)
    dst = numpy.zeros(300, dtype=numpy.int16)
    k3.launch((2, 1), (256, 1), 300, src, dst, arrays="copy")
    if not numpy.array_equal(dst, numpy.arange(300) + 1) or not (src == -1.0).all():
        raise AssertionError("float32 into int16, copied: %s %s" % (dst[:4], src[:4]))

    # A raise still brings back what was written before it.
    k4 = hybridkernel(raise_after_writing)
    out = numpy.zeros(16)
    try:
        k4.launch((1, 1), (16, 1), 16, out, arrays="copy")
    except ValueError as exc:
        if "five" not in str(exc):
            raise AssertionError("the wrong ValueError: %s" % exc)
    else:
        raise AssertionError("a raise in a kernel with copied arrays was lost")
    if not (out == 7.0).all():
        raise AssertionError("what the kernel wrote before raising: %s" % (out,))

    # And the keyword says no to what it does not know.
    for bad, error in (({"arrays": "pinned"}, ValueError), ({"arrays": 1}, ValueError),
                       ({"array": "copy"}, TypeError)):
        try:
            k4.launch((1, 1), (16, 1), 16, out, **bad)
        except error:
            pass
        else:
            raise AssertionError("launch accepted %r" % (bad,))

    # Copies are device memory, and 2000 launches must give all of it back.
    before = device_memory_used()
    big = numpy.zeros(1 << 20)
    for _ in range(2000):
        try:
            k4.launch((1, 1), (16, 1), 16, big, arrays="copy")
        except ValueError:
            pass
    grown = None if before is None else device_memory_used() - before
    if grown is not None and grown > 8:
        raise AssertionError("device memory grew by %d MiB over 2000 copied launches" % grown)
    return "%d pairs of views in both modes, a read-only input, a raise, %s" % (
        tried, "no leak" if grown is not None else "leak check skipped")


# --------------------------------------------------------------------------
# typed arrays: the same numbers, without a thing per cell.
#
# `a: NDArray[numpy.float32]` tells the kernel what a cell is, and a subscript
# becomes a load or a store of that type. Two things must hold: an annotated
# kernel writes what its unannotated twin writes, and an array that is not
# what the annotation says is refused rather than read as something else.
# --------------------------------------------------------------------------


def stencil_plain(n, src, dst, counts):
    i = threadIdx.x + blockIdx.x * blockDim.x
    if i < n:
        # Clamped with min and max rather than a conditional expression: the
        # transcoder evaluates both arms of one, and the arm not taken would
        # index outside the array.
        left = src[max(i - 1, 0)]
        right = src[min(i + 1, n - 1)]
        dst[i] = (left + 2 * src[i] + right) / 4
        counts[i] += i % 7


def stencil_typed(n: int, src: NDArray[numpy.float32], dst: NDArray[numpy.float64],
                  counts: NDArray[numpy.int16]):
    i = threadIdx.x + blockIdx.x * blockDim.x
    if i < n:
        # Clamped with min and max rather than a conditional expression: the
        # transcoder evaluates both arms of one, and the arm not taken would
        # index outside the array.
        left = src[max(i - 1, 0)]
        right = src[min(i + 1, n - 1)]
        dst[i] = (left + 2 * src[i] + right) / 4
        counts[i] += i % 7


def table_plain(n, m, out):
    row = threadIdx.y + blockIdx.y * blockDim.y
    col = threadIdx.x + blockIdx.x * blockDim.x
    if row < n and col < m:
        out[row, col] = out[row, col] * 2 + row * m + col


def table_typed(n: int, m: int, out: NDArray[numpy.int64]):
    row = threadIdx.y + blockIdx.y * blockDim.y
    col = threadIdx.x + blockIdx.x * blockDim.x
    if row < n and col < m:
        out[row, col] = out[row, col] * 2 + row * m + col


def read_first(cells: NDArray[numpy.float64]):
    return cells[0]


def through_a_function(out, other):
    # `other` is not annotated here, so the launcher has nothing to check it
    # against; the device function is, and finds out on the device.
    out[0] = read_first(other)


@stage("typed arrays: the same numbers, and the wrong dtype refused")
def run_typed_arrays():
    n = 5000
    rng = numpy.random.default_rng(11)
    src = rng.random(n).astype(numpy.float32)
    results = []
    for fn in (stencil_plain, stencil_typed):
        k = hybridkernel(fn)
        dst = numpy.zeros(n)
        counts = numpy.arange(n, dtype=numpy.int16)
        k.launch(((n + 255) // 256, 1), (256, 1), n, src, dst, counts)
        results.append((dst, counts))
    if "hybpython::nparray<float>" not in hybridkernel(stencil_typed).source:
        raise AssertionError("the annotated kernel was not typed by its annotations")
    if not numpy.array_equal(results[0][0], results[1][0]) or \
            not numpy.array_equal(results[0][1], results[1][1]):
        raise AssertionError("an annotated stencil and its twin disagree")
    wide = src.astype(numpy.float64)
    want = (numpy.concatenate((wide[:1], wide[:-1])) + 2 * wide +
            numpy.concatenate((wide[1:], wide[-1:]))) / 4
    if not numpy.allclose(results[1][0], want, rtol=0, atol=1e-12):
        raise AssertionError("the annotated stencil is not numpy's")

    # Two axes, a view that is not contiguous, and a copy as well as a map.
    tables = []
    for fn in (table_plain, table_typed):
        k = hybridkernel(fn)
        for mode in ("map", "copy"):
            base = numpy.arange(40 * 66, dtype=numpy.int64).reshape(40, 66)
            view = base[:, ::2]
            k.launch((3, 3), (16, 16), 40, 33, view, arrays=mode)
            tables.append(base)
    for other in tables[1:]:
        if not numpy.array_equal(tables[0], other):
            raise AssertionError("a two-axis kernel and its annotated twin disagree")

    # The wrong dtype, a list and the wrong rank, each by name.
    k = hybridkernel(stencil_typed)
    dst = numpy.zeros(n)
    counts = numpy.zeros(n, dtype=numpy.int16)
    refused = 0
    for bad, said in (((n, src.astype(numpy.float64), dst, counts), "NDArray[float32] was given an array of float64"),
                      ((n, src, dst, counts.astype(numpy.int32)), "NDArray[int16] was given an array of int32"),
                      ((n, [1.0, 2.0], dst, counts), "NDArray[float32] was given a list")):
        try:
            k.launch((1, 1), (16, 1), *bad)
        except Exception as exc:  # noqa: BLE001
            if said not in str(exc):
                raise AssertionError("refused, but as: %s" % exc)
            refused += 1
        else:
            raise AssertionError("launch took %s" % said)
    try:
        k.launch((1, 1), (16, 1), 16, numpy.zeros((16, 2), dtype=numpy.float32), dst, counts)
    except here("rank", TypeError, ValueError) as exc:
        if here("rank", "annotation", "with a sequence") not in str(exc):
            raise AssertionError("the wrong rank, refused as: %s" % exc)
        refused += 1
    else:
        raise AssertionError("an array of the wrong rank was read")

    # What the launcher cannot see: a device function's own annotation.
    k = hybridkernel(through_a_function)
    out = numpy.zeros(4)
    k.launch((1, 1), (1, 1), out, numpy.full(4, 3.0))
    if out[0] != 3.0:
        raise AssertionError("a device function read %s from a float64 array" % out[0])
    out[:] = -1.0
    try:
        k.launch((1, 1), (1, 1), out, numpy.full(4, 3, dtype=numpy.int32))
    except TypeError:
        refused += 1
    else:
        expected_here("annotated device function", "a device function read an int32 array as float64: %s" % out[0])
    if out[0] != here("annotated device function", 0.0, 3.0):
        raise AssertionError("the refused read answered %s, not zero" % out[0])
    # And the context is still there.
    k.launch((1, 1), (1, 1), out, numpy.full(4, 5.0))
    if out[0] != 5.0:
        raise AssertionError("the launch after a refused one wrote %s" % out[0])

    # An index outside a typed array is still an IndexError, and writes nothing.
    k = hybridkernel(stencil_typed)
    try:
        k.launch((1, 1), (32, 1), 32, src[:16], dst, counts)
    except IndexError:
        refused += 1
    else:
        raise AssertionError("an index outside a typed array went through")
    return "two kernels agree with their twins; %d misuses refused" % refused


# --------------------------------------------------------------------------


@stage("module cache: reused, and dropped with its context")
def run_module_cache(k):
    n = 256
    x = numpy.ones(n)
    y = numpy.zeros(n)

    def launch():
        y[:] = 0.0
        k.launch((1, 1), (n, 1), n, 2.0, x, y)
        if not (y == 2.0).all():
            raise AssertionError("saxpy wrote %s" % (y[:4],))

    launch()
    first = k.hc.get("_module")
    if first is None:
        raise AssertionError("the kernel holds no module after a launch")
    launch()
    if k.hc.get("_module") is not first:
        raise AssertionError("the module was reloaded between two launches")

    # A recompiled kernel is a different image and must not run the old one.
    k.hc = hybridizer.compile(k.hc)
    launch()
    second = k.hc.get("_module")
    if second is first:
        raise AssertionError("a relinked kernel kept the module of its old image")

    # A second init: under CUDA a new context, on top of the first, so the
    # module must be reloaded; HIP keeps the device's primary context, where
    # the module stays good.
    if hybridizer.init(BACKEND) != BACKEND:
        raise AssertionError("a second init did not answer %s" % BACKEND)
    launch()
    if BACKEND == "cuda" and k.hc.get("_module") is second:
        raise AssertionError("a module from the previous context was reused")
    if BACKEND == "cuda":
        return "kept across launches, reloaded after a recompile and after a new context"
    return "kept across launches and a second init, reloaded after a recompile"


# --------------------------------------------------------------------------
# targets: processfunction(fn, target=...): the initialised backend's by
# default, any backend's by name, anything else refused.
# --------------------------------------------------------------------------


@stage("targets: the backend's by default, unknown ones refused")
def run_targets():
    hc = hybridizer.processfunction(saxpy)
    if hc.get("target") != TARGET.get(BACKEND, BACKEND):
        raise AssertionError("the kernel dict says target %r" % hc.get("target"))
    named = hybridizer.processfunction(saxpy, target=TARGET.get(BACKEND, BACKEND))
    if named["source"] != hc["source"] or named["target"] != TARGET.get(BACKEND, BACKEND):
        raise AssertionError("target=%r generated something else than the default" % BACKEND)
    if hybridizer.processfunction(function=saxpy)["source"] != hc["source"]:
        raise AssertionError("the function passed by keyword generated something else")

    try:
        hybridizer.processfunction(saxpy, target="opencl")
    except ValueError as exc:
        if "unknown target 'opencl'" not in str(exc) or "cuda" not in str(exc):
            raise AssertionError("the refusal does not name the target and what is known: %s" % exc)
    else:
        raise AssertionError("an unknown target was accepted")
    try:
        hybridizer.processfunction(saxpy, target=3)
    except TypeError:
        pass
    else:
        raise AssertionError("a target that is not a str was accepted")

    # Refused before anything is transcoded. processlambda itself answers
    # "not implemented" on this Python -- it still reads bytecode -- so that
    # is all of it a test can reach today.
    double = lambda x: 2.0 * x  # noqa: E731 -- a lambda is what is being tested
    try:
        hybridizer.processlambda(double, target="opencl")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown target was accepted for a lambda")
    return "the kernel dict says %r; opencl and 3 refused" % BACKEND


# --------------------------------------------------------------------------
# overlapping views: two arguments sharing memory, the second reaching pages
# past the end of the first.
# --------------------------------------------------------------------------


def add_one_to_both(n1, a, n2, b):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n1:
        a[i] = a[i] + 1.0
        i += blockDim.x * gridDim.x
    syncthreads()
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n2:
        b[i] = b[i] + 1.0
        i += blockDim.x * gridDim.x


@stage("arrays: overlapping views, one past the other")
def run_overlapping_views():
    # Mapped, each argument is page-locked on its own, and the second
    # registration of memory that overlaps the first is refused by the
    # driver as already registered -- which says nothing about the pages the
    # second reaches beyond the first.
    k = hybridkernel(add_one_to_both)
    cells = 4096 // 8
    done = []
    for mode in ("map", "copy"):
        base = numpy.zeros(8 * cells)
        first = base[: 2 * cells]
        second = base[cells: 5 * cells]
        want = numpy.zeros(8 * cells)
        want[: 5 * cells] = 1.0
        want[cells: 2 * cells] = 2.0
        k.launch((1, 1), (256, 1), first.size, first, second.size, second, arrays=mode)
        if not numpy.array_equal(base, want):
            wrong = numpy.flatnonzero(base != want)
            raise AssertionError("arrays=%r: %d cells wrong, from %d to %d"
                                 % (mode, wrong.size, wrong[0], wrong[-1]))
        done.append(mode)
    return "both modes: %s" % ", ".join(done)


# --------------------------------------------------------------------------
# the backend-neutral API: init, backends, compile, and the neutral keys.
# --------------------------------------------------------------------------


@stage("neutral API: init, backends, compile")
def run_neutral_api():
    listed = {name: (usable, detail) for name, usable, detail in hybridizer.backends()}
    if not listed.get(BACKEND, (False,))[0]:
        raise AssertionError("backends() does not list %s as usable: %r" % (BACKEND, listed))
    if hybridizer.init() != BACKEND or hybridizer.init(BACKEND) != BACKEND:
        raise AssertionError("init() did not answer %s" % BACKEND)
    try:
        hybridizer.init("opencl")
    except ValueError as exc:
        if "unknown backend 'opencl'" not in str(exc):
            raise AssertionError("the refusal does not name the backend: %s" % exc)
    else:
        raise AssertionError("an unknown backend was accepted")

    hc = hybridizer.compile(hybridizer.processfunction(saxpy))
    for key in COMPILED.get(BACKEND, ("source", "intermediate", "binary", "log", "linklog")):
        if key not in hc:
            raise AssertionError("compile left no %r in the kernel dict" % key)
    if BACKEND == "cuda" and (hc["source"] != hc["cuda"] or hc["intermediate"] != hc["ptx"]
                              or hc["binary"] != hc["cubin"]):
        raise AssertionError("a neutral key and its CUDA name hold different things")

    n = 1000
    x = numpy.arange(n, dtype=numpy.float64)
    y = numpy.ones(n)
    hybridizer.launch(hc, 4, 1, 1, 128, 1, 1, 0, 0, n, 2.0, x, y)
    if not numpy.array_equal(y, 2.0 * numpy.arange(n) + 1.0):
        raise AssertionError("saxpy compiled by compile() computed something else")
    # A kernel holding only the neutral keys launches as well.
    bare = {k: v for k, v in hc.items() if k not in ("cuda", "ptx", "cubin", "nvrtclog", "linkerinfo")}
    y[:] = 1.0
    hybridizer.launch(bare, 4, 1, 1, 128, 1, 1, 0, 0, n, 2.0, x, y)
    if not numpy.array_equal(y, 2.0 * numpy.arange(n) + 1.0):
        raise AssertionError("a kernel with only the neutral keys computed something else")
    return "%s: %s; saxpy through compile(), and with only the neutral keys" % (
        BACKEND, listed[BACKEND][1])


def main():
    global BACKEND
    print("python     ", sys.version.split()[0])
    print("numpy      ", numpy.__version__)
    print("hybridizer ", hybridizer.version())
    BACKEND = hybridizer.init()
    print("backend    ", BACKEND)
    print()

    kernels = []
    ks = build_saxpy()
    if ks is not None:
        kernels.append(("saxpy", ks))
        run_saxpy(ks)
    run_saxpy_elsewhere()
    run_saxpy_typed()

    if ks is not None and BACKEND == "cuda":
        check_ptx_target(ks)

    kb = build_barrier()
    if kb is not None:
        kernels.append(("barrier", kb))
        run_barrier(kb)

    kr = build_reduction()
    if kr is not None:
        kernels.append(("reduction", kr))
        run_reduction(kr)

    ka = build_atomics()
    if ka is not None:
        kernels.append(("atomics", ka))
        run_atomics(ka)

    kc = build_claim()
    if kc is not None:
        kernels.append(("claim", kc))
        run_claim(kc)

    run_wide_integers()
    run_misuse()
    if ks is not None and not skipped_here("leaks"):
        run_leaks(ks)
    run_numpy_arguments()
    run_raise()
    run_indices()
    run_array_modes()
    run_typed_arrays()
    run_targets()
    run_overlapping_views()
    run_neutral_api()
    run_directions()
    run_device_arrays()

    km = build_mandelbrot()
    if km is not None:
        kernels.append(("mandelbrot", km))
        run_mandelbrot(km)

    # Last, because it makes a second context and everything above was built
    # in the first.
    if ks is not None and not skipped_here("module cache"):
        run_module_cache(ks)

    report_differences()
    if FAILURES:
        print("FAILED: %s" % ", ".join(FAILURES))
    else:
        print("all stages passed")

    if "--dump" in sys.argv:
        for name, k in kernels:
            print("\n======== %s: generated CUDA ========" % name)
            print(k.source)

    return len(FAILURES)



# --------------------------------------------------------------------------
# Metal's differences, down here so that no line the golden files record
# moved: how its generated source spells shared memory (the block's arena,
# see hybpython.metal.h), and its lack of 64-bit atomics.
# --------------------------------------------------------------------------

SHARED = {"metal": "hybpy_group_slot"}


def wide_float():
    """The floating-point dtype the atomics stages add into: float64, except
    on Metal, which has no 64-bit atomics."""
    return numpy.float32 if BACKEND == "metal" else numpy.float64


def float64_refused(k, n, values, counts, bins):
    """On Metal, that an atomic add on a float64 cell is refused with a
    TypeError naming the reason, rather than done non-atomically."""
    if BACKEND != "metal":
        return ""
    try:
        k.launch((4, 1), (256, 1), n, values, counts, numpy.zeros(bins))
    except TypeError as e:
        if "64-bit" not in str(e):
            raise
        return "; float64 refused"
    raise AssertionError("an atomic add on a float64 cell was not refused")



# --------------------------------------------------------------------------
# In and Out: what arrays="copy" sends and brings back. Down here so that no
# kernel line the golden files record moved. What an array holds cannot tell
# a copy that was skipped from one that brought back the same numbers, so the
# bytes are counted: _transfer_info() is the array data the marshaller has
# copied each way since the extension was loaded.
# --------------------------------------------------------------------------

from hybridizer import In, Out  # noqa: E402


def plus_one_typed(n: int, x: In[NDArray[numpy.float64]], y: Out[NDArray[numpy.float64]]):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        y[k] = x[k] + 1.0


def plus_one_both_ways(n: int, x: NDArray[numpy.float64], y: NDArray[numpy.float64]):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        y[k] = x[k] + 1.0


def plus_one(n: int, x: In, y: Out):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        y[k] = x[k] + 1.0


def twos(n: int, x: Out, y: Out):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        y[k] = 2.0


def sum_of(n: int, x: In, y: In, out: Out):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        out[k] = x[k] + y[k]


def set_cell(a, k, v):
    a[k] = v
    return 0


def write_in_elsewhere(n: int, x: In, y):
    # Not a store into x, so not refused: what x is handed to is not followed.
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        set_cell(x, k, -1.0)
        y[k] = x[k]


def transferred(k, *args, **options):
    """(bytes to the device, bytes back) for one launch of k."""
    up, down = hybridizer._hybridizer._transfer_info()
    k.launch(((args[0] + 255) // 256, 1), (256, 1), *args, **options)
    after = hybridizer._hybridizer._transfer_info()
    return after[0] - up, after[1] - down


def expect(what, got, want):
    if got != here("transfers", want, (0, 0)):
        raise AssertionError("%s: %r bytes (to the device, back), expected %r" % (what, got, want))


@stage("In and Out: what arrays=\"copy\" moves")
def run_directions():
    n = 1000
    size = 8 * n

    # Separate arrays: In is only sent, Out only brought back, and without
    # either both go both ways -- which is what proves the count counts.
    # Each kernel is named where hybridkernel is called, for golden_dump.py.
    for k in (hybridkernel(plus_one_typed), hybridkernel(plus_one)):
        name = k.hc["kernelname"]
        x, y = numpy.arange(float(n)), numpy.full(n, 7.0)
        expect(name, transferred(k, n, x, y, arrays="copy"), (size, size))
        if not numpy.array_equal(y, numpy.arange(float(n)) + 1.0):
            raise AssertionError("%s, copied: %s" % (name, y[:4]))
        x, y = numpy.arange(float(n)), numpy.full(n, 7.0)
        expect(name + ", mapped", transferred(k, n, x, y), (0, 0))
        if not numpy.array_equal(y, numpy.arange(float(n)) + 1.0):
            raise AssertionError("%s, mapped: %s" % (name, y[:4]))
    k = hybridkernel(plus_one_both_ways)
    expect("neither", transferred(k, n, numpy.arange(float(n)), numpy.zeros(n), arrays="copy"),
           (2 * size, 2 * size))

    # A read-only array is still an input, In or not.
    x = numpy.arange(float(n))
    x.flags.writeable = False
    expect("read-only, neither", transferred(k, n, x, numpy.zeros(n), arrays="copy"),
           (2 * size, size))
    expect("read-only and In", transferred(hybridkernel(plus_one), n, x, numpy.zeros(n),
                                           arrays="copy"), (size, size))

    # What the device wrote into an In array stays there when copied, and
    # lands when mapped: In changes no transfer then.
    k = hybridkernel(write_in_elsewhere)
    for mode, want in (("copy", numpy.arange(float(n))), ("map", numpy.full(n, -1.0))):
        x, y = numpy.arange(float(n)), numpy.zeros(n)
        k.launch(((n + 255) // 256, 1), (256, 1), n, x, y, arrays=mode)
        if not numpy.array_equal(x, want) or not (y == -1.0).all():
            raise AssertionError("an In array written on the device, %s: %s %s" % (mode, x[:4], y[:4]))

    # Views of one array are one range, sent if one of them is not Out and
    # brought back if one is not In.
    m = 300
    a = numpy.arange(900.0)
    expect("In and Out views", transferred(hybridkernel(plus_one), m, a[0:600], a[300:900],
                                           arrays="copy"), (7200, 7200))
    want = numpy.arange(900.0)
    want[300:600] = numpy.arange(300.0) + 1.0
    if not numpy.array_equal(a, want):
        raise AssertionError("In and Out views of one array: %d cells differ" % int((a != want).sum()))
    a = numpy.zeros(900)
    expect("two Out views", transferred(hybridkernel(twos), m, a[0:600], a[300:900],
                                        arrays="copy"), (0, 7200))
    if not (a[300:600] == 2.0).all():
        raise AssertionError("two Out views of one array: %s" % (a[300:304],))
    a, out = numpy.arange(900.0), numpy.zeros(m)
    expect("two In views", transferred(hybridkernel(sum_of), m, a[0:600], a[300:900], out,
                                       arrays="copy"), (7200, 8 * m))
    if not numpy.array_equal(out, numpy.arange(300.0) * 2 + 300.0):
        raise AssertionError("two In views of one array: %s" % (out[:4],))
    a = numpy.arange(float(n))
    expect("one array, In and Out", transferred(hybridkernel(plus_one), n, a, a, arrays="copy"),
           (size, size))
    if not numpy.array_equal(a, numpy.arange(float(n)) + 1.0):
        raise AssertionError("one array passed as In and as Out: %s" % (a[:4],))

    # An Out view with cells of others between its own is sent all the same:
    # its range comes back whole, and the cells between would come back as
    # whatever the device block held.
    base = numpy.arange(float(n))
    span = 8 * (n - 2) + 8
    expect("a strided Out view", transferred(hybridkernel(plus_one), n // 2,
                                             numpy.arange(float(n // 2)), base[::2],
                                             arrays="copy"), (8 * (n // 2) + span, span))
    if not numpy.array_equal(base[1::2], numpy.arange(1.0, float(n), 2.0)) or \
            not numpy.array_equal(base[::2], numpy.arange(float(n // 2)) + 1.0):
        raise AssertionError("a strided Out view and the cells between its own: %s" % (base[:4],))

    # A list is read back after every launch, an In list is not, in either mode.
    k = hybridkernel(write_in_elsewhere)
    for mode in ("map", "copy"):
        xs, y = [1.0, 2.0], numpy.zeros(2)
        k.launch((1, 1), (256, 1), 2, xs, y, arrays=mode)
        if xs != [1.0, 2.0] or not (y == -1.0).all():
            raise AssertionError("an In list, %s: %s %s" % (mode, xs, y))

    # Out on what cannot come back is refused, naming the parameter.
    k = hybridkernel(twos)
    ro = numpy.zeros(4)
    ro.flags.writeable = False
    refused = 0
    for bad, said in (((2.5, numpy.zeros(4)), "Parameter 2 is annotated Out and was given a float"),
                      (((1.0, 2.0), numpy.zeros(4)), "Parameter 2 is annotated Out and was given a tuple"),
                      ((numpy.zeros(4), ro), "Parameter 3 is annotated Out and was given a read-only array")):
        try:
            k.launch((1, 1), (4, 1), 4, *bad, arrays="copy")
        except Exception as exc:  # noqa: BLE001
            if said not in str(exc):
                raise AssertionError("refused, but as: %s" % exc)
            refused += 1
        else:
            raise AssertionError("launch took %s" % said)
    return "copies counted in 12 launches; %d refusals" % refused


# --------------------------------------------------------------------------
# Device arrays: device_array(a) copies a's cells to device memory once, and a
# launch given one moves nothing, in either arrays= mode and whatever In or
# Out says. Down here so that no kernel line the golden files record moved.
# Its own copies are counted by _transfer_info() with launch's: device_array
# and copy_from one way, to_host the other.
# --------------------------------------------------------------------------


def accumulate(n: int, x: In[NDArray[numpy.float64]], total: NDArray[numpy.float64]):
    k = threadIdx.x + blockIdx.x * blockDim.x
    if k < n:
        total[k] += x[k]


def counted(what, want, action):
    """What action() returns, after checking the bytes it copied each way."""
    before = hybridizer._hybridizer._transfer_info()
    out = action()
    after = hybridizer._hybridizer._transfer_info()
    expect(what, (after[0] - before[0], after[1] - before[1]), want)
    return out


def refused_with(what, said, action, error=Exception):
    try:
        action()
    except error as exc:  # noqa: BLE001
        if said not in str(exc):
            raise AssertionError("%s refused, but as: %s" % (what, exc))
        return 1
    raise AssertionError("%s was accepted" % what)


@stage("device arrays: kept on the device, nothing moved")
def run_device_arrays():
    n = 1000
    size = 8 * n
    grid = ((n + 255) // 256, 1)

    # Made once: a snapshot of x, which stays x's own afterwards.
    x = numpy.arange(float(n))
    dx = counted("device_array", (size, 0), lambda: hybridizer.device_array(x))
    if not isinstance(dx, here("DeviceArray", hybridizer.DeviceArray, hybridizer.python.DeviceArray)):
        raise AssertionError("device_array made a %s" % type(dx).__name__)
    got = (dx.shape, str(dx.dtype), dx.ndim, dx.nbytes, dx.backend)
    if got != ((n,), "float64", 1, size, BACKEND):
        raise AssertionError("shape, dtype, ndim, nbytes, backend: %r" % (got,))
    x[:] = -7.0

    # Launched three times, in both modes, In and not: nothing is copied, and
    # what the kernel wrote is there for the next launch.
    k = hybridkernel(accumulate)
    total = hybridizer.device_array(numpy.zeros(n))
    for mode in ("map", "copy", "copy"):
        counted("accumulate, " + mode, (0, 0), lambda: k.launch(grid, (256, 1), n, dx, total, arrays=mode))
    host = counted("to_host", (0, size), total.to_host)
    if not numpy.array_equal(host, 3.0 * numpy.arange(float(n))):
        raise AssertionError("three launches into a device array: %s" % (host[:4],))
    if not (x == -7.0).all():
        raise AssertionError("the array a device array was made from changed: %s" % (x[:4],))
    host[:] = 0.0
    if total.to_host()[1] != 3.0:
        raise AssertionError("to_host gave a view of the device array, not a copy")

    # In and Out, typed or bare: still nothing, either way.
    for kernel in (hybridkernel(plus_one_typed), hybridkernel(plus_one)):
        name = kernel.hc["kernelname"]
        for mode in ("map", "copy"):
            y = hybridizer.device_array(numpy.full(n, 7.0))
            counted(name + ", " + mode, (0, 0),
                    lambda: kernel.launch(grid, (256, 1), n, dx, y, arrays=mode))
            if not numpy.array_equal(y.to_host(), numpy.arange(float(n)) + 1.0):
                raise AssertionError("%s into a device array, %s: %s" % (name, mode, y.to_host()[:4]))

    # Beside a numpy array, the numpy array is copied as it would be alone.
    k = hybridkernel(plus_one_both_ways)
    y = numpy.zeros(n)
    counted("a device array and a numpy array", (size, size),
            lambda: k.launch(grid, (256, 1), n, dx, y, arrays="copy"))
    if not numpy.array_equal(y, numpy.arange(float(n)) + 1.0):
        raise AssertionError("a numpy array beside a device array: %s" % (y[:4],))

    # The same device array for two parameters is the same memory: each
    # thread reads its cell through one and writes it through the other.
    d = hybridizer.device_array(numpy.arange(float(n)))
    counted("one device array twice", (0, 0), lambda: k.launch(grid, (256, 1), n, d, d, arrays="copy"))
    if not numpy.array_equal(d.to_host(), numpy.arange(float(n)) + 1.0):
        raise AssertionError("one device array passed twice: %s" % (d.to_host()[:4],))

    # device_empty copies nothing: what a kernel writes into it is what comes
    # back, and it has the shape and dtype asked for, float64 unless said.
    empty = counted("device_empty", (0, 0), lambda: hybridizer.device_empty(n))
    got = (empty.shape, str(empty.dtype), empty.ndim, empty.nbytes, empty.backend)
    if got != ((n,), "float64", 1, size, BACKEND):
        raise AssertionError("device_empty: shape, dtype, ndim, nbytes, backend: %r" % (got,))
    k_both = hybridkernel(plus_one_both_ways)
    counted("launch into device_empty", (0, 0), lambda: k_both.launch(grid, (256, 1), n, dx, empty))
    if not numpy.array_equal(empty.to_host(), numpy.arange(float(n)) + 1.0):
        raise AssertionError("a kernel into device_empty: %s" % (empty.to_host()[:4],))
    for dtype in (numpy.float32, "int16", numpy.bool_):
        t = hybridizer.device_empty((2, 3, 4), dtype=dtype)
        a = (numpy.arange(24) % 5).astype(dtype).reshape(2, 3, 4)
        t.copy_from(a)
        if (t.shape, t.dtype) != ((2, 3, 4), a.dtype) or not numpy.array_equal(t.to_host(), a):
            raise AssertionError("device_empty of %s: %r %s" % (a.dtype, t.shape, t.dtype))
    for what, said, action, error in (
            ("an empty axis", "every axis of shape must have at least one cell, not (0, 3)",
             lambda: hybridizer.device_empty((0, 3)), ValueError),
            ("float16", "A numpy argument has a dtype no kernel can hold: 'e'",
             lambda: hybridizer.device_empty(3, numpy.float16), Exception),
            ("no axis", "A numpy argument has an unsupported number of axes",
             lambda: hybridizer.device_empty(()), Exception),
            ("a negative axis", "", lambda: hybridizer.device_empty((-1,)), ValueError)):
        refused_with("device_empty, " + what, said, action, error)

    # copy_from writes it again, from any layout of the same shape and dtype.
    wide = numpy.arange(2.0 * n)
    counted("copy_from", (size, 0), lambda: d.copy_from(wide[::-2]))
    if not numpy.array_equal(d.to_host(), wide[::-2]):
        raise AssertionError("copy_from a reversed strided view: %s" % (d.to_host()[:4],))

    # Views are stored as their own cells, and two axes keep their shape.
    k = hybridkernel(table_typed)
    base = numpy.arange(40 * 66, dtype=numpy.int64).reshape(40, 66)
    view = base[:, ::2]
    t = hybridizer.device_array(view)
    if t.shape != (40, 33) or not numpy.array_equal(t.to_host(), view):
        raise AssertionError("a strided two-axis view: %r" % (t.shape,))
    counted("two axes", (0, 0), lambda: k.launch((3, 3), (16, 16), 40, 33, t))
    k.launch((3, 3), (16, 16), 40, 33, view)
    if not numpy.array_equal(t.to_host(), view):
        raise AssertionError("a two-axis kernel on a device array and on the numpy view disagree")
    column = numpy.arange(30.0).reshape(10, 3)[:, 1]
    if not numpy.array_equal(hybridizer.device_array(column).to_host(), column):
        raise AssertionError("a column, stored and read back")

    # Every dtype a kernel can hold goes and comes back as it was.
    dtypes = (numpy.float64, numpy.float32, numpy.int64, numpy.int32, numpy.int16, numpy.int8,
              numpy.uint64, numpy.uint32, numpy.uint16, numpy.uint8, numpy.bool_)
    for dtype in dtypes:
        a = (numpy.arange(24) % 5).astype(dtype).reshape(2, 3, 4)
        back = hybridizer.device_array(a).to_host()
        if back.dtype != a.dtype or back.shape != a.shape or not numpy.array_equal(back, a):
            raise AssertionError("%s did not come back as it went" % numpy.dtype(dtype).name)

    # A typed parameter checks a device array's dtype at launch, and its rank
    # on the device, as it does a numpy array's.
    k = hybridkernel(stencil_typed)
    src = hybridizer.device_array(numpy.arange(16, dtype=numpy.float32))
    dst, counts = numpy.zeros(16), numpy.zeros(16, dtype=numpy.int16)
    k.launch((1, 1), (16, 1), 16, src, dst, counts)
    if dst[5] != 5.0:
        raise AssertionError("a typed kernel read %s from a float32 device array" % dst[5])
    refused = refused_with("a float64 device array for NDArray[float32]",
                           "NDArray[float32] was given a device array of float64",
                           lambda: k.launch((1, 1), (16, 1), 16, hybridizer.device_array(numpy.zeros(16)),
                                            dst, counts))
    refused += refused_with("a two-axis device array for a one-axis subscript",
                            here("rank", "annotation", "with a sequence"),
                            lambda: k.launch((1, 1), (16, 1), 16,
                                             hybridizer.device_array(numpy.zeros((16, 2), numpy.float32)),
                                             dst, counts), here("rank", TypeError, ValueError))

    # What launch refuses, device_array refuses, in the same words; and what
    # is not available yet is refused by name.
    for what, said, action in (
            ("arrays=\"map\"", "arrays=\"map\", a device array that is a view of the host array, "
             "is not available yet", lambda: hybridizer.device_array(x, arrays="map")),
            ("arrays=\"pinned\"", "arrays must be \"copy\"", lambda: hybridizer.device_array(x, arrays="pinned")),
            ("a list", "a must be a numpy array, not list", lambda: hybridizer.device_array([1.0])),
            ("an empty axis", "A numpy argument has an empty axis",
             lambda: hybridizer.device_array(numpy.zeros((0, 3)))),
            ("float16", "A numpy argument has a dtype no kernel can hold: 'e'",
             lambda: hybridizer.device_array(numpy.zeros(3, dtype=numpy.float16))),
            ("big-endian", "A numpy argument is not in native byte order",
             lambda: hybridizer.device_array(numpy.zeros(3, dtype=">f8"))),
            ("no axis", "A numpy argument has an unsupported number of axes",
             lambda: hybridizer.device_array(numpy.zeros(()))),
            ("copy_from another shape", "the array is float64 of shape (999,), and this device "
             "array holds float64 of shape (1000,)", lambda: dx.copy_from(numpy.zeros(n - 1))),
            ("copy_from another dtype", "the array is float32 of shape (1000,)",
             lambda: dx.copy_from(numpy.zeros(n, numpy.float32))),
            ("DeviceArray()", "cannot create", lambda: hybridizer.DeviceArray())):
        refused += refused_with(what, said, action)

    # free() releases it now; using it afterwards says so, and a second free
    # does nothing.
    d.free()
    d.free()
    for what, action in (("to_host", d.to_host), ("copy_from", lambda: d.copy_from(numpy.zeros(n))),
                         ("launch", lambda: hybridkernel(plus_one).launch(grid, (256, 1), n, d, y))):
        refused += refused_with(what + " after free()", "has been freed", action, RuntimeError)

    # Collected or freed, its memory goes back.
    before = device_memory_used()
    for _ in range(200):
        hybridizer.device_array(numpy.zeros(1 << 17))
        hybridizer.device_array(numpy.zeros(1 << 17)).free()
    grown = None if before is None else device_memory_used() - before
    if grown is not None and grown > 8:
        raise AssertionError("device memory grew by %d MiB over 400 device arrays of 1 MiB" % grown)

    # A second init: under CUDA a new context, in which the array is refused,
    # and freeing or collecting it is harmless; HIP and Metal keep theirs.
    if hybridizer.init(BACKEND) != BACKEND:
        raise AssertionError("a second init did not answer %s" % BACKEND)
    if BACKEND == "cuda":
        refused += refused_with("a device array from the previous context", "no longer the current one",
                                lambda: hybridizer.launch(hybridkernel(accumulate).hc, 4, 1, 1, 256, 1, 1,
                                                          0, 0, n, dx, total))
        refused += refused_with("to_host from the previous context", "no longer the current one",
                                total.to_host, RuntimeError)
        dx.free()
        del total
    else:
        hybridkernel(accumulate).launch(grid, (256, 1), n, dx, total)
        if not numpy.array_equal(total.to_host(), 4.0 * numpy.arange(float(n))):
            raise AssertionError("a device array after a second init: %s" % (total.to_host()[:4],))
    import gc
    gc.collect()
    return "launches moved nothing; %d dtypes; %d refusals; %s over 400 arrays" % (
        len(dtypes), refused, "leak check skipped" if grown is None else "%+d MiB" % grown)


# --------------------------------------------------------------------------
# The python backend's differences, down here for the same reason. It runs
# the kernel's Python on the host (hybridizer.python): there is no device
# memory, no module, nothing compiled, and it transcodes for CUDA to check
# what a GPU would take. And it runs Python's semantics, not the generated
# code's -- each place a stage depends on the device's is named in PYTHON,
# with why, and checked only where it holds.
# --------------------------------------------------------------------------

INTERMEDIATE = {"cuda": "PTX", "python": "nothing compiled"}
TARGET = {"python": "cuda"}
COMPILED = {"python": ("source", "boundscheck")}

PYTHON = {
    "leaks": "no device memory to leak",
    "module cache": "no module is loaded: the function runs as it is",
    "transfers": "nothing is copied to a device or back: the kernel is handed the caller's "
                 "arrays, or a copy of its own for an input that does not come back, and "
                 "_transfer_info() counts none of it; what In and Out do is checked by the "
                 "arrays' contents",
    "DeviceArray": "a device array made here is a hybridizer.python.DeviceArray, which holds "
                   "host memory; hybridizer.DeviceArray is the extension's type, which "
                   "cannot be derived from",
    # The kernel's semantics, which are Python's here.
    "index outside": "an index outside its array raises IndexError here, and the thread "
                     "stops there; on the device the access is skipped, and the thread "
                     "carries on to write its 2.0",
    "rank": "the device finds an array of the wrong rank at the first subscript, and "
            "raises TypeError; here the subscript gives a row, and storing it raises "
            "numpy's ValueError",
    "annotated device function": "a device function's NDArray annotation is checked by "
                                 "the device at the subscript; here nothing reads "
                                 "annotations, and the int32 array is read as it is",
    # The order the threads run in.
    "from_the_end": "a race in the kernel: thread 0 writes a[-n] while thread 7 reads "
                    "a[-8], the same cell, with no barrier between. A GPU runs the "
                    "warp's eight threads in step, so every read comes first; here "
                    "thread 0 runs to its end first, and thread 7 reads what it wrote",
}

# What from_the_end reads when its threads run one after the other.
LOCKSTEP = [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 9.0]


# The differences met in this run, printed at the end.
MET = []


def report_differences():
    """A blank line, then each difference met in this run with its reason --
    in a function, so that main() keeps the length the golden files' line
    numbers were recorded with."""
    print()
    for what in MET:
        print("differs on %s, as recorded: %s -- %s" % (BACKEND, what, PYTHON[what]))
    if MET:
        print()


def here(what, device, python):
    """What a check expects: `device` on a GPU; `python` on the python
    backend, for a difference PYTHON names with its reason."""
    if BACKEND != "python":
        return device
    if what not in MET:
        MET.append(what)
    return python


def expected_here(what, failure):
    """A failure on a GPU; on the python backend, the difference PYTHON
    names, with its reason."""
    if BACKEND != "python":
        raise AssertionError(failure)
    here(what, None, None)


def skipped_here(what):
    """Whether a stage, or a check inside one, depends on what this backend
    does not have or does not do; if so, say so."""
    reason = PYTHON.get(what) if BACKEND == "python" else None
    if reason is not None:
        print("%-36s skipped on %s: %s" % (what, BACKEND, reason))
    return reason is not None


if __name__ == "__main__":
    sys.exit(main())
