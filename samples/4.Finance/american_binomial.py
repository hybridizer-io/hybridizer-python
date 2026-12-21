# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Price a book of American puts on Cox-Ross-Rubinstein binomial trees.

Each option has its own tree: its spot, strike, volatility and maturity set
the up and down factors and the probabilities. The price comes from backward
induction, from the payoffs at maturity to the root, one step at a time, and
at every node an American put is worth the larger of holding it (the
discounted expectation of the two nodes after it) and exercising it now
(strike - spot). Each step needs the whole of the step after it, and the
max() at every node keeps the recurrence from being folded into a formula or
vectorized along the time axis.

NumPy can only vectorize across the nodes of a step, or, as here, across the
options too, on a block of options x nodes, and still loops over the steps in
Python. With @parallel the textbook double loop over steps and nodes is
written once in plain Python, and each option runs it on its own GPU thread.

A kernel has no array of its own whose size is known only at run time (local
lists are literals of a fixed length), so each thread keeps its row of node
values in a column of a scratch array, work[node, option], passed in. It is a
device array from device_empty: it is written and read thousands of times
per option and never needs to leave the GPU, and the [node, option] layout
lets neighbouring threads, one option each, read neighbouring cells. Only
the prices come back.

The prices are checked against NumPy on the same trees, against the same
trees with early exercise turned off (an American put is worth at least its
European), and those European prices against Black-Scholes, which the tree
approaches as the steps grow. NumPy on the CPU, in one process and on blocks
of options shared between processes, is timed against the GPU.
"""

import argparse
import math
import os
import sys
import time

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import CpuPool, init, report, show_source, tune  # noqa: E402

import hybridizer  # noqa: E402
from hybridizer import In, Out, parallel  # noqa: E402


RATE = 0.03
SLICES = (256, 512, 1024, 2048, 4096)   # options per NumPy block tried


@parallel
def american_put(options: int, steps: int, rate: float, exercise: int,
                 spot: In[NDArray[numpy.float64]], strike: In[NDArray[numpy.float64]],
                 sigma: In[NDArray[numpy.float64]], maturity: In[NDArray[numpy.float64]],
                 work: NDArray[numpy.float64], prices: Out[NDArray[numpy.float64]]):
    for option in range(options):
        dt = maturity[option] / steps
        up = math.exp(sigma[option] * math.sqrt(dt))
        down = 1.0 / up
        growth = math.exp(rate * dt)
        p = (growth - down) / (up - down)
        p_up = p / growth                  # discounted probabilities
        p_down = (1.0 - p) / growth
        up2 = up * up
        k = strike[option]
        # At maturity node i has spot S * up**i * down**(steps - i).
        low = spot[option] * down ** steps
        s = low
        for i in range(steps + 1):
            work[i, option] = max(k - s, 0.0)
            s *= up2
        # Back from step steps - 1 to step 0, counted forwards: a range with a
        # negative step does not run on the device yet.
        for back in range(steps):
            j = steps - 1 - back
            low *= up                      # spot at node 0 of step j
            s = low
            below = work[0, option]
            for i in range(j + 1):
                above = work[i + 1, option]
                value = p_down * below + p_up * above
                if exercise:
                    value = max(value, k - s)
                work[i, option] = value
                below = above
                s *= up2
        prices[option] = work[0, option]


def tree_cpu(spot, strike, sigma, maturity, rate, steps, exercise=True):
    """The same trees in NumPy, for a block of options at once: one row of
    nodes x options per step, and the steps in a Python loop."""
    dt = maturity / steps
    up = numpy.exp(sigma * numpy.sqrt(dt))
    down = 1.0 / up
    growth = numpy.exp(rate * dt)
    p = (growth - down) / (up - down)
    p_up, p_down = p / growth, (1.0 - p) / growth
    # At maturity spots[i] = spot * down**steps * up2**i, multiplied in the
    # kernel's order; each earlier step's spots are the next one's times up.
    spots = numpy.empty((steps + 1, len(spot)))
    spots[0] = spot * down ** steps
    spots[1:] = up * up
    numpy.cumprod(spots, axis=0, out=spots)
    values = numpy.maximum(strike - spots, 0.0)
    scratch = numpy.empty_like(values)
    for j in range(steps - 1, -1, -1):
        v, t = values[:j + 1], scratch[:j + 1]
        numpy.multiply(values[1:j + 2], p_up, out=t)
        v *= p_down
        v += t
        if exercise:
            s = spots[:j + 1]
            s *= up                         # the spots of step j
            numpy.subtract(strike, s, out=t)
            numpy.maximum(v, t, out=v)
    return values[0].copy()


def cpu_slice(arrays, part, steps):
    spot, strike, sigma, maturity, prices = arrays
    prices[part] = tree_cpu(spot[part], strike[part], sigma[part], maturity[part], RATE, steps)


def cpu_one_process(book, steps, size):
    """The NumPy trees in this process, a block of options at a time."""
    prices = numpy.empty(len(book[0]))
    for a in range(0, len(prices), size):
        part = slice(a, a + size)
        prices[part] = tree_cpu(*(x[part] for x in book), RATE, steps)
    return prices


def black_scholes_put(spot, strike, sigma, maturity, rate):
    erf = numpy.vectorize(math.erf)
    root_t = sigma * numpy.sqrt(maturity)
    d1 = (numpy.log(spot / strike) + (rate + 0.5 * sigma * sigma) * maturity) / root_t
    d2 = d1 - root_t
    cdf = lambda x: 0.5 * (1.0 + erf(x / math.sqrt(2.0)))  # noqa: E731
    return strike * numpy.exp(-rate * maturity) * cdf(-d2) - spot * cdf(-d1)


def make_book(options):
    rng = numpy.random.default_rng(7)
    return (rng.uniform(80.0, 120.0, options),     # spot
            rng.uniform(80.0, 120.0, options),     # strike
            rng.uniform(0.10, 0.50, options),      # volatility
            rng.uniform(0.25, 2.00, options))      # maturity in years


def gpu_prices(book, steps, exercise=True):
    """The book on the GPU; the scratch rows are allocated in GPU memory and
    released, and only the prices come back."""
    options = len(book[0])
    prices = numpy.empty(options)
    work = hybridizer.device_empty((steps + 1, options))
    american_put(options, steps, RATE, int(exercise), *book, work, prices)
    work.free()
    return prices


def best_of(repeats, run):
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = run()
        timings.append(time.perf_counter() - start)
    return result, min(timings)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--options", type=positive_int,
                        help="options in the book (default: 16384, 256 in the python backend)")
    parser.add_argument("--steps", type=positive_int,
                        help="tree steps (default: 512, 64 in the python backend)")
    parser.add_argument("--repeats", type=positive_int,
                        help="timed runs, the fastest kept (default: 3, 1 in the python backend)")
    parser.add_argument("--cpu-workers", type=positive_int,
                        help="NumPy processes (default: the fastest number measured, "
                             "1 in the python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    backend = init()
    emulated = backend == "python"
    options = args.options or (256 if emulated else 16384)
    steps = args.steps or (64 if emulated else 512)
    repeats = args.repeats or (1 if emulated else 3)
    book = make_book(options)

    american_put.prepare()
    if not emulated:
        gpu_prices(tuple(x[:128] for x in book), 4)    # wake the GPU up, outside the timings
    american, gpu_seconds = best_of(repeats, lambda: gpu_prices(book, steps))
    european = gpu_prices(book, steps, exercise=False)

    # NumPy, a block of options at a time. The block size, and the number of
    # processes, are those that run a tree of a quarter of the steps fastest.
    short = max(1, steps // 4)
    size = min(SLICES, key=lambda s: best_of(1, lambda: cpu_one_process(book, short, s))[1])
    reference, cpu_seconds = best_of(repeats, lambda: cpu_one_process(book, steps, size))
    cpu_text = "NumPy (1 process) %.1f ms" % (cpu_seconds * 1e3)
    one_seconds, pool_error = cpu_seconds, 0.0

    def open_pool(n):
        pool = CpuPool(n, *[((options,), "float64")] * 5)
        for array, values in zip(pool.arrays, book):
            array[:] = values
        return pool

    def measure(pool, size):
        start = time.perf_counter()
        pool.map(cpu_slice, options, size, short)
        return (time.perf_counter() - start,)

    workers = args.cpu_workers or (1 if emulated else None)
    if workers != 1:
        workers, (size,) = tune(open_pool, measure, options, SLICES, workers)
    if workers > 1:
        with open_pool(workers) as pool:
            measure(pool, size)                         # start the processes
            _, pool_seconds = best_of(repeats, lambda: pool.map(cpu_slice, options, size, steps))
            pool_error = float(numpy.max(numpy.abs(pool.arrays[4] - reference)))
        cpu_text += ", NumPy (%d processes) %.1f ms" % (workers, pool_seconds * 1e3)
        cpu_seconds = min(cpu_seconds, pool_seconds)

    # (a) The same trees in the kernel and in NumPy, to rounding.
    error = float(numpy.max(numpy.abs(american - reference)))
    # (b) The right to exercise early is worth something or nothing: an
    # American put is worth at least its European and its exercise value
    # (to rounding: the tree's root spot is S * down**steps * up**steps).
    premium = american - european
    bounded = bool(numpy.all(premium >= 0.0)
                   and numpy.all(american >= numpy.maximum(book[1] - book[0], 0.0) - 1e-9))
    # (c) Without early exercise the tree converges to Black-Scholes as
    # 1/steps; on this book its error stays below 0.075 x spot / steps.
    bs = black_scholes_put(*book, RATE)
    tolerance = 0.1 * book[0] / steps
    bs_error = float(numpy.max(numpy.abs(european - bs)))
    converged = bool(numpy.all(numpy.abs(european - bs) <= tolerance)
                     and numpy.all(american >= bs - tolerance))
    ok = error <= 1e-9 and pool_error <= 1e-9 and bounded and converged

    label = "python backend" if emulated else backend.upper()
    timing = "%s, %s %.1f ms" % (cpu_text, label, gpu_seconds * 1e3)
    if not emulated:
        timing += " (%.1fx vs 1 process" % (one_seconds / gpu_seconds)
        if cpu_seconds < one_seconds:
            timing += ", %.1fx vs the fastest NumPy" % (cpu_seconds / gpu_seconds)
        timing += ")"
    report("american_binomial", ok,
           "%s puts x %d steps, max |kernel - NumPy| %.1e, early exercise worth %.4f on average"
           "%s, European tree within %.1e of Black-Scholes%s, %s (best of %d)"
           % (format(options, ","), steps, max(error, pool_error), float(premium.mean()),
              "" if bounded else " (AN AMERICAN PUT PRICED BELOW ITS EUROPEAN OR ITS EXERCISE)",
              bs_error, "" if converged else " (NOT WITHIN 0.1 x spot / steps)", timing,
              repeats))
    show_source(american_put)


if __name__ == "__main__":
    main()
