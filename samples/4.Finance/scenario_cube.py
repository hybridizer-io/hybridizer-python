# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Price a book of options on one cube of Monte Carlo scenarios kept on the GPU.

One kernel simulates geometric Brownian motion: every path, every trading
day of a year, written into a cube of spot prices. A second kernel prices
one instrument of the book from that cube -- a European, an arithmetic
Asian or an up-and-out call, at one strike -- and is launched once per
instrument, each launch reading the whole cube again. That is how a risk
engine works: scenarios generated once, every trade of the book priced on
the same ones.

Given numpy arrays, launch makes the cube visible to the GPU for one launch
and releases it after, so a cube of a hundred megabytes crosses between
host and GPU at every one of the book's launches. device_empty allocates it
in GPU memory, where it is written and read and never leaves: only the
payoffs of each instrument come back.

The same two kernels run three ways -- numpy arrays mapped (launch's
default), numpy arrays copied (arrays="copy"), and the cube as a device
array -- and must agree to the bit. The prices are checked against numpy
pricing the same cube, the European calls against Black-Scholes, and every
up-and-out call against the European call it knocks out of.

NumPy on the CPU, on slices of the paths shared between processes, then does
the same work -- same draws, the cube in memory, read again for every
instrument -- and is timed against them.
"""

import argparse
import math
import os
import sys
import time

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import CpuPool, Kernel, init, report, shared_memory_fits, show_source, tune  # noqa: E402

import hybridizer  # noqa: E402
from hybridizer import In, Out, blockDim, blockIdx, gridDim, threadIdx  # noqa: E402


SPOT = 100.0
RATE = 0.03
VOLATILITY = 0.25
MATURITY = 1.0
BARRIER = 140.0
TWO_PI = 2.0 * math.pi
INV_2_32 = 1.0 / 4294967296.0     # an xorshift32 state, never 0, to a uniform in (0, 1)

EUROPEAN, ASIAN, UP_AND_OUT = 0, 1, 2
KINDS = {EUROPEAN: "European", ASIAN: "Asian", UP_AND_OUT: "up-and-out"}
STRIKES = (80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0)
BOOK = [(kind, strike) for kind in KINDS for strike in STRIKES]

THREADS = 128


def simulate(paths: int, steps: int, drift: float, shock: float,
             seeds: In[NDArray[numpy.uint32]], cube: Out[NDArray[numpy.float64]]):
    # cube[step, path]: neighbouring threads, neighbouring paths, write
    # neighbouring cells, as the pricing kernel reads them.
    path = int(blockIdx.x * blockDim.x + threadIdx.x)
    stride = gridDim.x * blockDim.x
    while path < paths:
        state = int(seeds[path])
        spot = SPOT
        cube[0, path] = spot
        for step in range(1, steps + 1):
            # Two draws of an unsigned xorshift32 (the masks keep the left
            # shifts in 32 bits), turned into a normal by Box-Muller.
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            u1 = state * INV_2_32
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            u2 = state * INV_2_32
            z = math.sqrt(-2.0 * math.log(u1)) * math.cos(TWO_PI * u2)
            spot *= math.exp(drift + shock * z)
            cube[step, path] = spot
        path += stride


def price(paths: int, steps: int, kind: int, strike: float, barrier: float,
          discount: float, cube: In[NDArray[numpy.float64]],
          payoffs: Out[NDArray[numpy.float64]]):
    path = int(blockIdx.x * blockDim.x + threadIdx.x)
    stride = gridDim.x * blockDim.x
    while path < paths:
        total = 0.0
        high = cube[0, path]
        for step in range(1, steps + 1):
            spot = cube[step, path]
            total += spot
            high = max(high, spot)
        last = cube[steps, path]
        if kind == ASIAN:
            value = max(total / steps - strike, 0.0)
        elif kind == UP_AND_OUT:
            value = max(last - strike, 0.0) if high < barrier else 0.0
        else:
            value = max(last - strike, 0.0)
        payoffs[path] = discount * value
        path += stride


def path_seeds(paths):
    """A nonzero xorshift32 state per path, from a hash of its index."""
    state = numpy.arange(paths, dtype=numpy.uint32) ^ 0x9E3779B9
    state ^= state >> 16
    state *= 0x7FEB352D
    state ^= state >> 15
    state *= 0x846CA68B
    state ^= state >> 16
    state[state == 0] = 1
    return state


def model(steps):
    """The per-step drift and shock of log(spot), and the discount factor."""
    dt = MATURITY / steps
    return ((RATE - 0.5 * VOLATILITY ** 2) * dt, VOLATILITY * math.sqrt(dt),
            math.exp(-RATE * MATURITY))


def run_book(sim, pricer, seeds, steps, mode):
    """Simulate the cube and price the book on it; answer the (price,
    standard error) of every instrument, the cube as numpy, and the elapsed
    seconds. mode is "map" or "copy", for a cube held in a numpy array and
    passed that way, or "device", for a cube kept in GPU memory -- whose
    seconds include allocating it."""
    paths = len(seeds)
    drift, shock, discount = model(steps)
    grid, block = (min(256, (paths + THREADS - 1) // THREADS), 1), (THREADS, 1)
    payoffs = numpy.empty(paths)
    arrays = "map" if mode == "device" else mode
    start = time.perf_counter()
    if mode == "device":
        # Nothing to copy: the simulation writes every cell.
        cube = hybridizer.device_empty((steps + 1, paths))
    else:
        cube = numpy.empty((steps + 1, paths))
    sim.launch(grid, block, (paths, steps, drift, shock, seeds, cube), arrays=arrays)
    prices = []
    for kind, strike in BOOK:
        pricer.launch(grid, block, (paths, steps, kind, strike, BARRIER, discount,
                                    cube, payoffs), arrays=arrays)
        prices.append((float(payoffs.mean()),
                       float(payoffs.std(ddof=1)) / math.sqrt(paths)))
    seconds = time.perf_counter() - start
    if mode == "device":
        host = cube.to_host()       # for the checks, outside the timing
        cube.free()
    else:
        host = cube
    return prices, host, seconds


def simulate_cpu(cube, seeds, steps, drift, shock):
    """The simulation kernel, vectorized over a slice of the paths."""
    state = seeds.copy()
    spot = numpy.full(len(seeds), SPOT)
    cube[0] = spot
    for step in range(1, steps + 1):
        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5
        u1 = state * INV_2_32
        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5
        u2 = state * INV_2_32
        z = numpy.sqrt(-2.0 * numpy.log(u1)) * numpy.cos(TWO_PI * u2)
        spot *= numpy.exp(drift + shock * z)
        cube[step] = spot


def price_cpu(cube, payoffs, steps, kind, strike, discount):
    """The pricing kernel on a slice of the paths, reading only what it needs."""
    last = cube[steps]
    if kind == EUROPEAN:
        value = numpy.maximum(last - strike, 0.0)
    elif kind == ASIAN:
        total = numpy.zeros(cube.shape[1])
        for step in range(1, steps + 1):
            total += cube[step]
        value = numpy.maximum(total / steps - strike, 0.0)
    else:
        high = cube[0].copy()
        for step in range(1, steps + 1):
            numpy.maximum(high, cube[step], out=high)
        value = numpy.where(high < BARRIER, numpy.maximum(last - strike, 0.0), 0.0)
    payoffs[:] = discount * value


def simulate_slice(arrays, part, steps, drift, shock):
    cube, seeds, _ = arrays
    simulate_cpu(cube[:, part], seeds[part], steps, drift, shock)


def price_slice(arrays, part, steps, kind, strike, discount):
    cube, _, payoffs = arrays
    price_cpu(cube[:, part], payoffs[part], steps, kind, strike, discount)


def open_cpu(workers, seeds, steps):
    """A pool holding the cube, the seeds and the payoffs."""
    paths = len(seeds)
    pool = CpuPool(workers, ((steps + 1, paths), "float64"), (paths, "uint32"),
                   (paths, "float64"))
    pool.arrays[1][:] = seeds
    return pool


def run_cpu(pool, sim_size, price_size, steps, book):
    """run_book on the CPU; answer the prices and the seconds spent in the
    simulation and in the pricing."""
    paths = len(pool.arrays[1])
    drift, shock, discount = model(steps)
    payoffs = pool.arrays[2]
    start = time.perf_counter()
    pool.map(simulate_slice, paths, sim_size, steps, drift, shock)
    simulated = time.perf_counter()
    prices = []
    for kind, strike in book:
        pool.map(price_slice, paths, price_size, steps, kind, strike, discount)
        prices.append((float(payoffs.mean()),
                       float(payoffs.std(ddof=1)) / math.sqrt(paths)))
    end = time.perf_counter()
    return prices, simulated - start, end - simulated


def numpy_book(cube, steps):
    """The book priced by numpy from the same cube, adding the steps in the
    kernel's order so that the sums round the same way."""
    _, _, discount = model(steps)
    total = numpy.zeros(cube.shape[1])
    for step in range(1, steps + 1):
        total += cube[step]
    high, last = cube.max(axis=0), cube[steps]
    prices = []
    for kind, strike in BOOK:
        if kind == ASIAN:
            value = numpy.maximum(total / steps - strike, 0.0)
        elif kind == UP_AND_OUT:
            value = numpy.where(high < BARRIER, numpy.maximum(last - strike, 0.0), 0.0)
        else:
            value = numpy.maximum(last - strike, 0.0)
        prices.append(float((discount * value).mean()))
    return prices


def black_scholes_call(strike):
    def cdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    root_t = VOLATILITY * math.sqrt(MATURITY)
    d1 = (math.log(SPOT / strike) + (RATE + 0.5 * VOLATILITY ** 2) * MATURITY) / root_t
    return SPOT * cdf(d1) - strike * math.exp(-RATE * MATURITY) * cdf(d1 - root_t)


def print_ladder(prices):
    print("%8s  %18s  %18s  %18s  %10s" % ("strike", "European", "Asian",
                                           "up-and-out %g" % BARRIER, "B-S"))
    for k, strike in enumerate(STRIKES):
        cells = ["%10.4f ± %.4f" % prices[i * len(STRIKES) + k] for i in range(len(KINDS))]
        print("%8g  %18s  %18s  %18s  %10.4f" % (strike, *cells, black_scholes_call(strike)))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=positive_int,
                        help="scenarios (default: 65536, 256 in the python backend)")
    parser.add_argument("--steps", type=positive_int,
                        help="time steps over the year (default: 252, 12 in the python backend)")
    parser.add_argument("--cpu-workers", type=positive_int,
                        help="NumPy processes (default: the fastest number measured, "
                             "1 in the Python backend)")
    parser.add_argument("--table", action="store_true", help="print the prices of the book")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    backend = init()
    emulated = backend == "python"
    paths = args.paths or (256 if emulated else 65536)
    steps = args.steps or (12 if emulated else 252)
    if paths < 2:
        parser.error("--paths must be at least 2")
    seeds = path_seeds(paths)

    sim, pricer = Kernel(simulate), Kernel(price)
    if not emulated:
        # Load the modules and wake the GPU up, outside the timings.
        for mode in ("map", "copy", "device"):
            run_book(sim, pricer, seeds[:THREADS], 2, mode)

    runs = [(name, run_book(sim, pricer, seeds, steps, mode))
            for name, mode in (("numpy mapped", "map"), ("numpy copied", "copy"),
                               ("device array", "device"))]

    prices, cube, resident_seconds = runs[-1][1]
    cpu_seconds, cpu_error, cpu_text = None, 0.0, "CPU skipped, /dev/shm too small"
    if shared_memory_fits((steps + 1) * paths * 8 + 12 * paths):
        # The CPU setup is measured on a shorter year and one instrument of
        # each kind.
        sample = BOOK[len(STRIKES) // 2::len(STRIKES)]
        short = max(1, steps // 4)
        workers, sizes = tune(
            lambda n: open_cpu(n, seeds, short),
            lambda pool, size: run_cpu(pool, size, size, short, sample)[1:],
            paths, (4096, 8192, 16384, 32768, 65536),
            args.cpu_workers or (1 if emulated else None))
        with open_cpu(workers, seeds, steps) as pool:
            run_cpu(pool, sizes[0], sizes[1], 1, sample)   # start the processes
            cpu_prices, *phases = run_cpu(pool, sizes[0], sizes[1], steps, BOOK)
        cpu_seconds = sum(phases)
        cpu_error = max(abs(p[0] - q[0]) for p, q in zip(prices, cpu_prices))
        cpu_text = "NumPy on the CPU (%d process%s) %.1f ms" % (
            workers, "es" if workers > 1 else "", cpu_seconds * 1e3)
    identical = all(r[0] == prices and numpy.array_equal(r[1], cube) for _, r in runs)
    # The pricing kernel against numpy on the same cube.
    reference = numpy_book(cube, steps)
    pricing_error = max(abs(p[0] - q) for p, q in zip(prices, reference))
    # The scenarios against the model: the European calls, within 4 standard
    # errors of Black-Scholes (the scheme is exact for GBM, so no bias).
    europeans = prices[:len(STRIKES)]
    sigmas = max(abs(p - black_scholes_call(k)) / se for (p, se), k in zip(europeans, STRIKES))
    # A knocked-out payoff is the European payoff or 0, path by path.
    knocked = prices[2 * len(STRIKES):]
    bounded = all(b[0] <= e[0] for b, e in zip(knocked, europeans))
    ok = (identical and pricing_error <= 1e-12 and cpu_error <= 1e-9 and sigmas <= 4.0
          and bounded)

    if args.table:
        print_ladder(prices)
    at_the_money = STRIKES.index(100.0)
    ladder = ", ".join("%s %.3f" % (KINDS[kind], prices[kind * len(STRIKES) + at_the_money][0])
                       for kind in KINDS)
    timing = ", ".join("%s %.1f ms" % (name, r[2] * 1e3) for name, r in runs)
    speedup = ", ".join("%.1fx vs %s" % (r[2] / resident_seconds, name.split()[1])
                        for name, r in runs[:-1])
    timing += ", " + cpu_text
    if cpu_seconds:
        speedup += ", %.1fx vs the CPU" % (cpu_seconds / resident_seconds)
    report("scenario_cube", ok,
           "%s paths x %d steps (%.3g MB cube), %d instruments: %s (device array %s), %s, "
           "at the money %s, Europeans within %.1f SE of Black-Scholes, "
           "max |price - numpy| %.1e%s"
           % (format(paths, ","), steps, cube.nbytes / 1e6, len(BOOK), timing, speedup,
              "results identical" if identical else "RESULTS DIFFER", ladder, sigmas,
              pricing_error, "" if bounded else " (A KNOCK-OUT PRICED ABOVE ITS EUROPEAN)"))
    show_source(sim)
    show_source(pricer)


if __name__ == "__main__":
    main()
