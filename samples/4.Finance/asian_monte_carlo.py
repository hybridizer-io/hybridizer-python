# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Price an arithmetic-average Asian call on a 512-step binomial model.

The model and deterministic draws follow the C# AsianMonteCarlo sample's
FP64 reference. NumPy and the GPU use FP64 for the full recurrence.
"""

import argparse
import math
import os
import statistics
import sys
import time

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import CpuPool, Kernel, init, report, show_source, tune  # noqa: E402

from hybridizer import In, Out, blockDim, blockIdx, gridDim, threadIdx  # noqa: E402


STEPS = 512
SPOT = 100.0
STRIKE = 100.0
UP = 1.0088780126085894
DOWN = 0.99120011290003818
THRESHOLD = 2161720499
DISCOUNT = math.exp(-0.05)


def path_seeds(paths):
    """Hash each path index with the same unsigned 32-bit mix as C#."""
    state = numpy.arange(paths, dtype=numpy.uint32) ^ 0x9E3779B9
    state ^= state >> 16
    state *= 0x7FEB352D
    state ^= state >> 15
    state *= 0x846CA68B
    state ^= state >> 16
    state[state == 0] = 1
    return state


def asian_monte_carlo(paths: int, seeds: In[NDArray[numpy.uint32]],
                     payoffs: Out[NDArray[numpy.float64]]):
    path = int(blockIdx.x * blockDim.x + threadIdx.x)
    stride = gridDim.x * blockDim.x
    while path < paths:
        state = int(seeds[path])
        spot = SPOT
        total = 0.0
        for _ in range(STEPS):
            # Mask the left shifts to reproduce unsigned xorshift32.
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            spot *= UP if state < THRESHOLD else DOWN
            total += spot
        payoffs[path] = max(total / STEPS - STRIKE, 0.0)
        path += stride


def cpu_payoffs(seeds):
    """Vectorize across independent paths, keeping the same step arithmetic."""
    state = seeds.copy()
    spot = numpy.full(len(seeds), SPOT)
    total = numpy.zeros_like(spot)
    for _ in range(STEPS):
        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5
        spot *= numpy.where(state < THRESHOLD, UP, DOWN)
        total += spot
    return numpy.maximum(total / STEPS - STRIKE, 0.0)


def cpu_slice(arrays, part):
    seeds, payoffs = arrays
    payoffs[part] = cpu_payoffs(seeds[part])


def cpu_parallel(pool, size):
    """cpu_payoffs on slices of the paths, in the pool's processes."""
    pool.map(cpu_slice, len(pool.arrays[0]), size)
    return pool.arrays[1]


def benchmark(calculate, repeats):
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        payoffs = calculate()
        price = DISCOUNT * payoffs.mean()
        stderr = DISCOUNT * payoffs.std(ddof=1) / math.sqrt(len(payoffs))
        timings.append(time.perf_counter() - start)
    return payoffs, price, stderr, 1000 * statistics.median(timings)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=positive_int,
                        help="number of paths (default: 262144 on GPU, 1024 in the Python backend)")
    parser.add_argument("--repeats", type=positive_int,
                        help="timed runs per implementation (default: 3 on GPU, 1 in the Python backend)")
    parser.add_argument("--cpu-workers", type=positive_int,
                        help="NumPy worker processes (default: the fastest number measured, "
                             "1 in the Python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()
    if args.paths is not None and not 2 <= args.paths <= 2**31 - 1:
        parser.error("--paths must be between 2 and 2147483647")

    backend = init()
    emulated = backend == "python"
    paths = args.paths or (1024 if emulated else 262144)
    repeats = args.repeats or (1 if emulated else 3)
    seeds = path_seeds(paths)
    output = numpy.empty(paths, dtype=numpy.float64)

    start = time.perf_counter()
    kernel = Kernel(asian_monte_carlo)
    compile_ms = 1000 * (time.perf_counter() - start)
    threads = 128
    grid = (min(256, (paths + threads - 1) // threads), 1)

    def gpu_payoffs():
        kernel.launch(grid, (threads, 1), (paths, seeds, output))
        return output

    reference, cpu_price, cpu_stderr, cpu_ms = benchmark(lambda: cpu_payoffs(seeds), repeats)
    timing = f"NumPy (1 process) {cpu_ms:.2f} ms"
    def open_pool(n):
        pool = CpuPool(n, (paths, "uint32"), (paths, "float64"))
        pool.arrays[0][:] = seeds
        return pool

    def measure(pool, size):
        start = time.perf_counter()
        cpu_parallel(pool, size)
        return (time.perf_counter() - start,)

    workers, (size,) = tune(open_pool, measure, paths,
                            (4096, 8192, 16384, 32768, 65536, 131072),
                            args.cpu_workers or (1 if emulated else None))
    with open_pool(workers) as pool:
        cpu_parallel(pool, size)        # start the processes outside the timed runs
        parallel, _, _, parallel_ms = benchmark(lambda: cpu_parallel(pool, size), repeats)
        parallel_error = numpy.max(numpy.abs(reference - parallel))
        del parallel                    # a view of the pool's memory
    best_cpu_ms = min(cpu_ms, parallel_ms)
    if workers > 1:
        timing += f", NumPy ({workers} processes) {parallel_ms:.2f} ms"

    if not emulated:
        gpu_payoffs()  # warm up the GPU
    output.fill(numpy.nan)
    payoffs, price, stderr, device_ms = benchmark(gpu_payoffs, repeats)
    gpu_error = numpy.max(numpy.abs(reference - payoffs))
    max_error = numpy.maximum(parallel_error, gpu_error)
    label = "python backend" if emulated else backend.upper()
    timing += f", {label} {device_ms:.2f} ms"
    if not emulated:
        timing += f" ({best_cpu_ms / device_ms:.1f}x vs fastest measured NumPy)"

    ok = max_error <= 1e-10 and math.isclose(price, cpu_price, rel_tol=0.0, abs_tol=1e-10)
    ok = ok and math.isclose(stderr, cpu_stderr, rel_tol=0.0, abs_tol=1e-10)
    report("asian_monte_carlo", ok,
           f"{paths:,} paths × {STEPS} steps, price {price:.6f} ± {stderr:.6f} (SE), "
           f"max payoff error {max_error:.2g}, {timing} "
           f"(median of {repeats}, compile {compile_ms:.1f} ms)")
    show_source(kernel)


if __name__ == "__main__":
    main()
