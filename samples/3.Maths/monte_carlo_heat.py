# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Estimate the steady-state temperature of a square by random walks.

The boundary temperature is x / side, so the exact solution inside the
square is also x / side. At each interior point we average the boundary
temperatures reached by walks that start there. A GPU thread handles a batch
of walks. The same batch function runs in CPython on one thread and across
multiple processes. NumPy, in processes too, runs the same walks a vector of
batches at a time: that is the CPU the GPU is to be compared with.
"""

import argparse
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import CpuPool, Kernel, cpu_count, init, report, show_source, tune  # noqa: E402

from hybridizer import blockDim, blockIdx, threadIdx  # noqa: E402


SIDE = 16
BATCHES_PER_POINT = 32


def walk_batch(batch, walks):
    batch_index = int(batch)
    point = batch_index // BATCHES_PER_POINT
    start_x = point % (SIDE - 1) + 1
    start_y = point // (SIDE - 1) + 1
    # Odd multiplication gives each batch a distinct nonzero 32-bit seed.
    state = ((batch_index + 1) * 2654435761) & 0xFFFFFFFF
    total = 0
    for _ in range(int(walks)):
        x, y = start_x, start_y
        while 0 < x < SIDE and 0 < y < SIDE:
            # xorshift32 with explicit truncation, identical on CPU and GPU.
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            direction = state & 3
            if direction == 0:
                x += 1
            elif direction == 1:
                y += 1
            elif direction == 2:
                x -= 1
            else:
                y -= 1
        # Sum the integer exit coordinates before converting to temperatures.
        total += x
    return total


def monte_carlo_heat(batches: int, walks: int, partial: NDArray[numpy.int64]):
    batch = threadIdx.x + blockIdx.x * blockDim.x
    if batch < batches:
        partial[batch] = walk_batch(batch, walks)


def walk_numpy(walks, partial, part):
    """walk_batch for the batches of the slice `part`, all at once: one lane
    per batch, each starting its next walk as soon as one reaches the edge."""
    lane = numpy.arange(part.start, part.stop)
    point = lane // BATCHES_PER_POINT
    home_x = point % (SIDE - 1) + 1
    home_y = point // (SIDE - 1) + 1
    state = (((lane + 1) * 2654435761) & 0xFFFFFFFF).astype(numpy.uint32)
    x, y = home_x.copy(), home_y.copy()
    left = numpy.full(len(lane), walks)
    partial[part] = 0
    while len(lane):
        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5
        direction = state & 3
        x += direction == 0
        x -= direction == 2
        y += direction == 1
        y -= direction == 3
        out = numpy.flatnonzero((x == 0) | (x == SIDE) | (y == 0) | (y == SIDE))
        if len(out):
            partial[lane[out]] += x[out]
            left[out] -= 1
            x[out] = home_x[out]
            y[out] = home_y[out]
            alive = left > 0
            if not alive.all():
                lane, state, x, y, left, home_x, home_y = (
                    a[alive] for a in (lane, state, x, y, left, home_x, home_y))


def walk_slice(arrays, part, walks):
    walk_numpy(walks, arrays[0], part)


def run_numpy(pool, size, walks):
    start = time.perf_counter()
    pool.map(walk_slice, len(pool.arrays[0]), size, walks)
    return time.perf_counter() - start


def run_cpu(walks, partial):
    start = time.perf_counter()
    for batch in range(len(partial)):
        partial[batch] = walk_batch(batch, walks)
    return time.perf_counter() - start


def run_cpu_parallel(walks, partial, pool, chunksize):
    start = time.perf_counter()
    partial[:] = list(pool.map(walk_batch, range(len(partial)), repeat(walks), chunksize=chunksize))
    return time.perf_counter() - start


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walks-per-batch", type=positive_int,
                        help="walks per batch (default: 32 on GPU, 2 in the Python backend)")
    parser.add_argument("--repeats", type=positive_int,
                        help="timed runs per implementation (default: 3 on GPU, 1 in the Python backend)")
    parser.add_argument("--cpu-workers", type=positive_int,
                        help="processes for CPython and for NumPy (default: every core for "
                             "CPython, the fastest number measured for NumPy)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    backend = init()
    emulated = backend == "python"
    cpython_workers = args.cpu_workers or cpu_count()
    walks = args.walks_per_batch or (2 if emulated else 32)
    repeats = args.repeats or (1 if emulated else 3)
    points = (SIDE - 1) ** 2
    batches = points * BATCHES_PER_POINT
    cpu = numpy.zeros(batches, dtype=numpy.int64)
    output = numpy.zeros_like(cpu)

    start = time.perf_counter()
    kernel = Kernel(monte_carlo_heat)
    compile_seconds = time.perf_counter() - start

    threads = 128
    grid = ((batches + threads - 1) // threads, 1)
    block = (threads, 1)
    launch_args = (batches, walks, output)
    if not emulated:
        kernel.launch(grid, block, launch_args)  # warm up the GPU

    cpu_times = [run_cpu(walks, cpu) for _ in range(repeats)]
    cpu_ms = 1000 * statistics.median(cpu_times)
    timing = f"CPython (1 thread) {cpu_ms:.2f} ms"
    same = True
    parallel_ms = None
    if cpython_workers > 1:
        parallel = numpy.empty_like(cpu)
        # Keep several chunks in flight per worker: walks from the centre
        # of the grid take longer on average than walks near an edge.
        chunksize = max(1, batches // (16 * cpython_workers))
        parallel_times = []
        with ProcessPoolExecutor(max_workers=cpython_workers, mp_context=get_context("spawn")) as pool:
            first_run = run_cpu_parallel(walks, parallel, pool, chunksize)
            for _ in range(repeats):
                parallel_times.append(run_cpu_parallel(walks, parallel, pool, chunksize))
                same &= numpy.array_equal(cpu, parallel)
        parallel_ms = 1000 * statistics.median(parallel_times)
        timing += (f", CPython ({cpython_workers} processes) {parallel_ms:.2f} ms "
                   f"({cpu_ms / parallel_ms:.1f}x, first run incl. startup {first_run * 1000:.1f} ms)")

    def open_pool(n):
        return CpuPool(n, (batches, "int64"))

    workers, (size,) = tune(
        open_pool, lambda pool, size: (run_numpy(pool, size, walks),),
        batches, (256, 512, 1024, 2048, 4096, 8192),
        args.cpu_workers or (1 if emulated else None))
    numpy_times = []
    with open_pool(workers) as pool:
        run_numpy(pool, size, walks)    # start the processes outside the timed runs
        for _ in range(repeats):
            pool.arrays[0].fill(-1)
            numpy_times.append(run_numpy(pool, size, walks))
            same &= numpy.array_equal(cpu, pool.arrays[0])
    numpy_ms = 1000 * statistics.median(numpy_times)
    timing += f", NumPy ({workers} process{'es' if workers > 1 else ''}) {numpy_ms:.2f} ms"

    kernel_times = []
    for _ in range(repeats):
        output.fill(-1)
        kernel_times.append(kernel.launch(grid, block, launch_args))
        same &= numpy.array_equal(cpu, output)

    walks_per_point = BATCHES_PER_POINT * walks
    temperatures = output.reshape(points, BATCHES_PER_POINT).sum(axis=1)
    temperatures = temperatures.reshape(SIDE - 1, SIDE - 1) / (SIDE * walks_per_point)
    exact = numpy.arange(1, SIDE) / SIDE
    error = float(numpy.max(numpy.abs(temperatures - exact)))
    # Each exit temperature is in [0, 1]. Hoeffding + a union bound over
    # the grid sets a tolerance that scales with the number of walks.
    tolerance = math.sqrt(math.log(2 * points / 1e-6) / (2 * walks_per_point))

    kernel_ms = 1000 * statistics.median(kernel_times)
    if emulated:
        timing += f", python backend {kernel_ms:.2f} ms"
    else:
        best_cpu_ms = min(t for t in (cpu_ms, parallel_ms, numpy_ms) if t is not None)
        timing += f", {backend.upper()} {kernel_ms:.2f} ms ({best_cpu_ms / kernel_ms:.1f}x vs fastest CPU)"
    match = "batch sums identical" if same else "batch sums differ"
    report("monte_carlo_heat", same and error <= tolerance,
           f"{batches * walks:,} walks, {timing} (median of {repeats}, "
           f"compile {compile_seconds * 1000:.1f} ms), {match}, "
           f"max temperature error {error:.4f} (limit {tolerance:.4f})")
    show_source(kernel)


if __name__ == "__main__":
    main()
