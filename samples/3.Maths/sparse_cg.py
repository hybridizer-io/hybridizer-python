# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Solve a sparse linear system by conjugate gradients, with its state kept on the GPU.

The matrix is a 3-D diffusion operator on a grid of a million cells,
stored as CSR arrays (rowptr, col, val): the 7-point Laplacian, zero on
the faces, plus random symmetric couplings between cells that share an
edge. Rows hold 4 to about 18 entries. The matrix-vector product is a
prange over rows whose inner loop runs from rowptr[i] to rowptr[i + 1]
and reads x[col[k]]: bounds and indices read from data, written as plain
Python. NumPy has no sparse product; the CPU version below uses
numpy.add.reduceat on an nnz-sized temporary of val * x[col].

Each iteration launches the product, two dot products and two vector
updates. With device arrays, the matrix and the four vectors stay in GPU
memory for the whole solve. A dot product is a grid-stride prange: each
thread adds its share in a register and writes one partial sum, and the
host adds the 16,384 partials. Python receives the two dot products of
each iteration and runs the convergence test itself.

The same kernels run on numpy arrays mapped (launch's default), on device
arrays, and with --copied on numpy arrays copied (arrays="copy"), and must
agree to the bit. NumPy on the CPU, the rows cut into bands shared
between threads, runs the same iterations and is timed against them. The
right-hand side is made from a known solution. The residual is recomputed
on the CPU with a separate matrix-vector product (numpy.bincount), and
the error against the known solution must be within the bound the
condition number gives.
"""

import argparse
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import cpu_count, init, report, show_source  # noqa: E402

import hybridizer  # noqa: E402
from hybridizer import In, Out, parallel, prange  # noqa: E402


TOLERANCE = 1e-8      # stop when |r| <= TOLERANCE |b|
COUPLING = 0.25       # chance that two cells sharing an edge are coupled
DOT_THREADS = 16384   # partial sums per dot product
MAX_ITERATIONS = 5000

# The default 256 blocks of 128 threads would give each thread about 30
# rows of a million; 8,192 blocks give each row its own thread, which an
# M5 Pro runs about a fifth faster.
ROW_BLOCKS = 8192


@parallel(blocks=ROW_BLOCKS)
def spmv(n: int, rowptr: In[NDArray[numpy.int32]], col: In[NDArray[numpy.int32]],
         val: In[NDArray[numpy.float64]], x: In[NDArray[numpy.float64]],
         y: Out[NDArray[numpy.float64]]):
    # One row per iteration; its length is read from rowptr.
    for i in range(n):
        s = 0.0
        for k in range(rowptr[i], rowptr[i + 1]):
            s += val[k] * x[col[k]]
        y[i] = s


@parallel
def dot(n: int, threads: int, a: In[NDArray[numpy.float64]], b: In[NDArray[numpy.float64]],
        partial: Out[NDArray[numpy.float64]]):
    # Thread t adds a[i] * b[i] for i = t, t + threads, ...: neighbouring
    # threads read neighbouring cells.
    for t in prange(threads):
        s = 0.0
        for i in range(t, n, threads):
            s += a[i] * b[i]
        partial[t] = s
    # partial is a numpy array: only it comes back from the GPU.
    return float(partial.sum())


@parallel(blocks=ROW_BLOCKS)
def advance(n: int, alpha: float, p: In[NDArray[numpy.float64]], q: In[NDArray[numpy.float64]],
            x: NDArray[numpy.float64], r: NDArray[numpy.float64]):
    for i in range(n):
        x[i] += alpha * p[i]
        r[i] -= alpha * q[i]


@parallel(blocks=ROW_BLOCKS)
def redirect(n: int, beta: float, r: In[NDArray[numpy.float64]], p: NDArray[numpy.float64]):
    for i in range(n):
        p[i] = r[i] + beta * p[i]


def diffusion_matrix(side, seed=7):
    """The CSR arrays (rowptr, col, val) of the operator on a side^3 grid,
    cells numbered x fastest. Every coupling of weight w between cells i
    and j puts -w at (i, j) and (j, i) and adds w to both diagonals, so the
    matrix is symmetric and diagonally dominant. A cell on the boundary
    also adds 1 to its diagonal for each missing face neighbour (the value
    outside the grid is zero), which makes the matrix positive definite."""
    n = side ** 3
    cell = numpy.arange(n, dtype=numpy.int64)
    coords = (cell % side, cell // side % side, cell // (side * side))
    strides = (1, side, side * side)
    rng = numpy.random.default_rng(seed)
    # Each pair once, from the cell with the lower number.
    face_neighbours = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    edge_neighbours = [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]
    rows, cols, vals = [], [], []
    diagonal = numpy.zeros(n)
    for offset in face_neighbours + edge_neighbours:
        inside = numpy.ones(n, dtype=bool)
        for c, d in zip(coords, offset):
            inside &= (c + d >= 0) & (c + d < side)
        i = cell[inside]
        if offset in face_neighbours:
            w = numpy.ones(i.size)
        else:
            i = i[rng.random(i.size) < COUPLING]
            w = rng.uniform(0.2, 1.0, i.size)
        j = i + sum(d * s for d, s in zip(offset, strides))
        rows += [i, j]
        cols += [j, i]
        vals += [-w, -w]
        diagonal += numpy.bincount(i, w, n) + numpy.bincount(j, w, n)
    for c in coords:
        diagonal += (c == 0) + (c == side - 1)
    rows.append(cell)
    cols.append(cell)
    vals.append(diagonal)
    row, col, val = (numpy.concatenate(a) for a in (rows, cols, vals))
    order = numpy.argsort(row * n + col)
    rowptr = numpy.zeros(n + 1, dtype=numpy.int64)
    numpy.cumsum(numpy.bincount(row, minlength=n), out=rowptr[1:])
    return (rowptr.astype(numpy.int32), col[order].astype(numpy.int32), val[order])


def condition_bound(side, rowptr, val):
    """An upper bound of the condition number. The couplings between edge
    neighbours form a positive semi-definite matrix, so the smallest
    eigenvalue is at least the 7-point Laplacian's; the largest is at most
    the largest sum of a row's absolute values (Gershgorin)."""
    lowest = 12.0 * math.sin(math.pi / (2 * (side + 1))) ** 2
    rows = numpy.repeat(numpy.arange(len(rowptr) - 1), numpy.diff(rowptr))
    largest = float(numpy.bincount(rows, numpy.abs(val)).max())
    return largest / lowest


def solve(matrix, b, mode, max_iterations=MAX_ITERATIONS):
    """Conjugate gradients from x = 0 on the GPU; answer x, the number of
    iterations and the elapsed seconds -- which, for mode "device", include
    copying the matrix and b to the GPU and x back. mode "map" and "copy"
    pass numpy arrays that way at every launch."""
    rowptr, col, val = matrix
    n = len(b)
    threads = min(DOT_THREADS, n)
    arrays = "map" if mode == "device" else mode
    product = spmv.with_options(arrays=arrays)
    inner = dot.with_options(arrays=arrays)
    step = advance.with_options(arrays=arrays)
    turn = redirect.with_options(arrays=arrays)
    partial = numpy.empty(threads)       # a numpy array in every mode: the host reads it
    limit = (TOLERANCE * float(numpy.sqrt(b @ b))) ** 2
    start = time.perf_counter()
    if mode == "device":
        rowptr, col, val = (hybridizer.device_array(a) for a in matrix)
        x = hybridizer.device_array(numpy.zeros(n))
        r, p = hybridizer.device_array(b), hybridizer.device_array(b)
        q = hybridizer.device_empty((n,))
    else:
        x, r, p, q = numpy.zeros(n), b.copy(), b.copy(), numpy.empty(n)
    rr = inner(n, threads, r, r, partial)
    iterations = 0
    while rr > limit and iterations < max_iterations:
        product(n, rowptr, col, val, p, q)
        alpha = rr / inner(n, threads, p, q, partial)
        step(n, alpha, p, q, x, r)
        rr_next = inner(n, threads, r, r, partial)
        turn(n, rr_next / rr, r, p)
        rr = rr_next
        iterations += 1
    result = x.to_host() if mode == "device" else x
    seconds = time.perf_counter() - start
    if mode == "device":
        for a in (rowptr, col, val, x, r, p, q):
            a.free()
    return result, iterations, seconds


class CpuSolver(object):
    """The same iterations with NumPy, the rows cut into bands of `band`
    rows shared between a pool's threads. Threads, not processes: the bands
    wait for each other three times per iteration, and NumPy releases
    Python's lock inside the array operations used here."""

    def __init__(self, pool, matrix, band):
        rowptr, col, val = matrix
        self.pool, self.n = pool, len(rowptr) - 1
        self.bands = []
        for first in range(0, self.n, band):
            rows = slice(first, min(first + band, self.n))
            lo, hi = int(rowptr[rows.start]), int(rowptr[rows.stop])
            # reduceat wants the start of each row within the band. It
            # would give a wrong value for an empty row; every row here
            # holds at least its diagonal.
            self.bands.append((rows, col[lo:hi], val[lo:hi], rowptr[rows] - lo))

    def _map(self, func, *args):
        return sum(self.pool.map(lambda band: func(band, *args), self.bands))

    @staticmethod
    def _product(band, p, q):
        rows, col, val, starts = band
        q[rows] = numpy.add.reduceat(val * p[col], starts)
        return float(p[rows] @ q[rows])

    @staticmethod
    def _advance(band, alpha, p, q, x, r):
        rows = band[0]
        x[rows] += alpha * p[rows]
        r[rows] -= alpha * q[rows]
        return float(r[rows] @ r[rows])

    @staticmethod
    def _redirect(band, beta, r, p):
        rows = band[0]
        p[rows] *= beta
        p[rows] += r[rows]
        return 0.0

    def solve(self, b, max_iterations=MAX_ITERATIONS):
        n = self.n
        limit = (TOLERANCE * float(numpy.sqrt(b @ b))) ** 2
        start = time.perf_counter()
        x, r, p, q = numpy.zeros(n), b.copy(), b.copy(), numpy.empty(n)
        rr = float(r @ r)
        iterations = 0
        while rr > limit and iterations < max_iterations:
            alpha = rr / self._map(self._product, p, q)
            rr_next = self._map(self._advance, alpha, p, q, x, r)
            self._map(self._redirect, rr_next / rr, r, p)
            rr = rr_next
            iterations += 1
        return x, iterations, time.perf_counter() - start


def fastest_cpu(matrix, b, threads=None):
    """The (threads, band) that runs a few iterations fastest on this machine."""
    cores = cpu_count()
    counts = [threads] if threads else sorted({1, max(1, cores // 3),
                                               max(1, 2 * cores // 3), cores})
    n = len(b)
    measured = {}
    for count in counts:
        with ThreadPoolExecutor(count) as pool:
            for band in sorted({min(n, s) for s in (32768, 131072)}):
                solver = CpuSolver(pool, matrix, band)
                measured[count, band] = min(solver.solve(b, 3)[2] for _ in range(2))
    return min(measured, key=measured.get)


def matvec_bincount(matrix, x):
    """A x by scattering val * x[col] into rows with numpy.bincount: another
    route than the GPU's and the CPU solver's, for the checks."""
    rowptr, col, val = matrix
    rows = numpy.repeat(numpy.arange(len(rowptr) - 1), numpy.diff(rowptr))
    return numpy.bincount(rows, val * x[col], len(rowptr) - 1)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", type=positive_int,
                        help="cells per side of the grid (default: 100, a million unknowns; "
                             "10 in the python backend)")
    parser.add_argument("--copied", action="store_true",
                        help="also time numpy arrays copied at every launch (several "
                             "seconds more at the default size)")
    parser.add_argument("--cpu-threads", type=positive_int,
                        help="NumPy threads (default: the fastest number measured, "
                             "1 in the Python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    backend = init()
    emulated = backend == "python"
    side = args.side or (10 if emulated else 100)
    if side < 2:
        parser.error("--side must be at least 2")

    matrix = diffusion_matrix(side)
    rowptr, col, val = matrix
    n = side ** 3
    lengths = numpy.diff(rowptr)
    exact = numpy.random.default_rng(1).standard_normal(n)
    b = matvec_bincount(matrix, exact)

    # Copying the 120 MB matrix and the vectors at every launch makes the
    # copied run the longest by far; it is optional.
    modes = [("numpy mapped", "map")] + ([("numpy copied", "copy")] if args.copied else [])
    modes.append(("device arrays", "device"))
    for kernel in (spmv, dot, advance, redirect):
        kernel.prepare()
    if not emulated:
        # Load the modules and wake the GPU up, outside the timings.
        for _, mode in modes:
            solve(matrix, b, mode, 2)

    runs = [(name, solve(matrix, b, mode)) for name, mode in modes]
    x, iterations, resident_seconds = runs[-1][1]
    identical = all(numpy.array_equal(x, r[0]) and r[1] == iterations for _, r in runs)

    threads, band = fastest_cpu(matrix, b, args.cpu_threads or (1 if emulated else None))
    with ThreadPoolExecutor(threads) as pool:
        cpu_x, cpu_iterations, cpu_seconds = CpuSolver(pool, matrix, band).solve(b)

    # The residuals, recomputed by another route than the solvers'. For any
    # x, |x - x*| / |x*| <= cond(A) |b - A x| / |b|.
    norm_b, norm_exact = float(numpy.linalg.norm(b)), float(numpy.linalg.norm(exact))
    condition = condition_bound(side, rowptr, val)
    (residual, error), (cpu_residual, cpu_error) = (
        (float(numpy.linalg.norm(b - matvec_bincount(matrix, s))) / norm_b,
         float(numpy.linalg.norm(s - exact)) / norm_exact) for s in (x, cpu_x))
    bound = condition * residual
    apart = float(numpy.linalg.norm(x - cpu_x)) / norm_exact
    # The GPU and the CPU add the dot products in different orders, so
    # their iterates differ by rounding and may stop one iteration apart.
    ok = (identical and iterations < MAX_ITERATIONS
          and residual <= TOLERANCE and error <= bound
          and cpu_residual <= TOLERANCE and cpu_error <= condition * cpu_residual
          and abs(iterations - cpu_iterations) <= 1)

    timing = ", ".join("%s %.1f ms" % (name, r[2] * 1e3) for name, r in runs)
    speedup = ", ".join("%.1fx vs %s" % (r[2] / resident_seconds, name.split()[1])
                        for name, r in runs[:-1])
    timing += ", NumPy on the CPU (%d thread%s) %.1f ms" % (
        threads, "s" if threads > 1 else "", cpu_seconds * 1e3)
    speedup += ", %.1fx vs the CPU" % (cpu_seconds / resident_seconds)
    report("sparse_cg", ok,
           "%s unknowns, %s nonzeros (%d to %d per row), %d iterations (CPU %d) to "
           "|b - Ax|/|b| %.1e: %s (device arrays %s), %s, |x - x*|/|x*| %.1e (bound %.1e), "
           "|x - x_cpu|/|x*| %.1e"
           % (format(n, ","), format(len(val), ","), lengths.min(), lengths.max(),
              iterations, cpu_iterations, residual, timing, speedup,
              "results identical" if identical else "RESULTS DIFFER", error, bound, apart))
    for kernel in (spmv, dot, advance, redirect):
        show_source(kernel)


if __name__ == "__main__":
    main()
