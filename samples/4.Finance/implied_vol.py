# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Recover the implied volatility of millions of European options.

Each option's Black-Scholes price is inverted with Newton's method, with a
bisection step whenever Newton would leave the bracket known to hold the
volatility. How many iterations that takes depends on the option, so the
natural code is a `while` loop per option that stops when its option has
converged, and with @parallel that loop is the GPU code. NumPy cannot stop
one element of an array early: its version keeps the options not yet
converged in arrays it compacts after every pass, and runs on one core and
in processes on all of them. Prices come from known volatilities: the check
is that every volatility comes back and reprices its option.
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
from common import CpuPool, init, report, shared_memory_fits, show_source, tune  # noqa: E402

from hybridizer import In, Out, parallel  # noqa: E402


RATE = 0.03
PUT, CALL = 0, 1          # the values of the kind array
VOL_MAX = 5.0             # the bracket starts as [0, VOL_MAX]
PRICE_TOL = 1e-13         # converged when |price(vol) - price| <= PRICE_TOL * spot
MAX_ITERATIONS = 100
INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
INV_SQRTPI = 1.0 / math.sqrt(math.pi)


@parallel
def implied_vol(n: int, kind: In[NDArray[numpy.int8]], spot: In[NDArray[numpy.float64]],
                strike: In[NDArray[numpy.float64]], maturity: In[NDArray[numpy.float64]],
                price: In[NDArray[numpy.float64]], vol: Out[NDArray[numpy.float64]],
                iterations: Out[NDArray[numpy.int32]]):
    for i in range(n):
        s = spot[i]
        t = maturity[i]
        target = price[i]
        phi = 1.0 if kind[i] == CALL else -1.0
        sqrt_t = math.sqrt(t)
        k_discounted = strike[i] * math.exp(-RATE * t)
        log_moneyness = math.log(s / k_discounted)
        # Start where the price is steepest in the volatility: Newton from
        # there does not overshoot far.
        sigma = max(math.sqrt(2.0 * abs(log_moneyness) / t), 0.1)
        lo = 0.0
        hi = VOL_MAX
        count = 0
        # Each option leaves this loop after its own number of iterations.
        while count < MAX_ITERATIONS:
            count += 1
            vol_sqrt_t = sigma * sqrt_t
            d1 = log_moneyness / vol_sqrt_t + 0.5 * vol_sqrt_t
            d2 = d1 - vol_sqrt_t
            # A call is S N(d1) - K' N(d2), a put K' N(-d2) - S N(-d1), with
            # N(x) = erfc(-x / sqrt 2) / 2. One expression for both keeps the
            # threads of a SIMD group, calls and puts mixed, on one path.
            value = 0.5 * phi * (s * math.erfc(-phi * INV_SQRT2 * d1)
                                 - k_discounted * math.erfc(-phi * INV_SQRT2 * d2))
            diff = value - target
            if abs(diff) <= PRICE_TOL * s:
                break
            # The price rises with the volatility: the root is below sigma
            # if the price is too high.
            if diff > 0.0:
                hi = sigma
            else:
                lo = sigma
            vega = s * INV_SQRT2PI * math.exp(-0.5 * d1 * d1) * sqrt_t
            step = sigma - diff / vega if vega > 0.0 else hi
            sigma = step if lo < step < hi else 0.5 * (lo + hi)
        vol[i] = sigma
        iterations[i] = count


# NumPy has no erf. W. J. Cody's rational approximations (SPECFUN, 1969)
# give erfc to double precision, vectorized.
_A = (3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
      3.20937758913846947e03, 1.85777706184603153e-1)
_B = (2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03,
      2.84423683343917062e03)
_C = (5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01,
      2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
      2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-8)
_D = (1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
      1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
      3.43936767414372164e03, 1.23033935480374942e03)
_P = (3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1,
      1.60837851487422766e-2, 6.58749161529837803e-4, 1.63153871373020978e-2)
_Q = (2.56852019228982242e00, 1.87295284992346725e00, 5.27905102951428412e-1,
      6.05183413124413191e-2, 2.33520497626869185e-3)


def _exp_minus_square(y):
    """exp(-y * y), with y * y split so that its rounding error is not
    multiplied by the exponential."""
    head = numpy.trunc(y * 16.0) / 16.0
    return numpy.exp(-head * head) * numpy.exp(-(y - head) * (y + head))


def erfc(x):
    y = numpy.abs(x)
    out = numpy.empty_like(y)
    near = y <= 0.46875
    far = y > 4.0
    mid = ~(near | far)
    z = y[near] ** 2
    num, den = _A[4] * z, z
    for a, b in zip(_A[:3], _B[:3]):
        num, den = (num + a) * z, (den + b) * z
    out[near] = 1.0 - y[near] * (num + _A[3]) / (den + _B[3])
    z = y[mid]
    num, den = _C[8] * z, z
    for c, d in zip(_C[:7], _D[:7]):
        num, den = (num + c) * z, (den + d) * z
    out[mid] = _exp_minus_square(z) * (num + _C[7]) / (den + _D[7])
    z = y[far]
    w = 1.0 / (z * z)
    num, den = _P[5] * w, w
    for p, q in zip(_P[:4], _Q[:4]):
        num, den = (num + p) * w, (den + q) * w
    out[far] = _exp_minus_square(z) * (INV_SQRTPI
                                      - w * (num + _P[4]) / (den + _Q[4])) / z
    negative = x < 0.0
    out[negative] = 2.0 - out[negative]
    return out


def numpy_price(phi, s, k_discounted, d1, d2):
    """The kernel's price expression, on arrays."""
    return 0.5 * phi * (s * erfc(-phi * INV_SQRT2 * d1) - k_discounted * erfc(-phi * INV_SQRT2 * d2))


def numpy_reprice(kind, spot, strike, maturity, sigma):
    sqrt_t = numpy.sqrt(maturity)
    k_discounted = strike * numpy.exp(-RATE * maturity)
    vol_sqrt_t = sigma * sqrt_t
    d1 = numpy.log(spot / k_discounted) / vol_sqrt_t + 0.5 * vol_sqrt_t
    return numpy_price(numpy.where(kind == CALL, 1.0, -1.0), spot, k_discounted, d1, d1 - vol_sqrt_t)


def numpy_implied_vol(kind, spot, strike, maturity, price, vol, iterations):
    """The same iteration on whole arrays. Each pass advances every option
    that has not converged; those that have are written out and dropped, so
    that the next pass computes only what is left."""
    active = numpy.arange(len(price))
    phi, s, target = numpy.where(kind == CALL, 1.0, -1.0), spot, price
    sqrt_t = numpy.sqrt(maturity)
    k_discounted = strike * numpy.exp(-RATE * maturity)
    log_moneyness = numpy.log(s / k_discounted)
    sigma = numpy.maximum(numpy.sqrt(2.0 * numpy.abs(log_moneyness) / maturity), 0.1)
    lo = numpy.zeros_like(sigma)
    hi = numpy.full_like(sigma, VOL_MAX)
    for count in range(1, MAX_ITERATIONS + 1):
        vol_sqrt_t = sigma * sqrt_t
        d1 = log_moneyness / vol_sqrt_t + 0.5 * vol_sqrt_t
        diff = numpy_price(phi, s, k_discounted, d1, d1 - vol_sqrt_t) - target
        done = numpy.abs(diff) <= PRICE_TOL * s
        if done.any():
            vol[active[done]] = sigma[done]
            iterations[active[done]] = count
            keep = ~done
            if not keep.any():
                return
            active, phi, s, target, sqrt_t, k_discounted, log_moneyness, sigma, lo, hi, d1, diff = (
                a[keep] for a in (active, phi, s, target, sqrt_t, k_discounted, log_moneyness,
                                  sigma, lo, hi, d1, diff))
        above = diff > 0.0
        hi = numpy.where(above, sigma, hi)
        lo = numpy.where(above, lo, sigma)
        vega = s * INV_SQRT2PI * numpy.exp(-0.5 * d1 * d1) * sqrt_t
        with numpy.errstate(divide="ignore", invalid="ignore"):
            step = numpy.where(vega > 0.0, sigma - diff / vega, hi)
        sigma = numpy.where((lo < step) & (step < hi), step, 0.5 * (lo + hi))
    vol[active] = sigma
    iterations[active] = MAX_ITERATIONS


def numpy_slice(arrays, part):
    kind, spot, strike, maturity, price, vol, iterations = arrays
    numpy_implied_vol(kind[part], spot[part], strike[part], maturity[part], price[part],
                      vol[part], iterations[part])


def make_book(n, seed=11):
    """Options of every moneyness from 3 standard deviations in the money to 3
    out, with their prices at known volatilities."""
    rng = numpy.random.default_rng(seed)
    kind = rng.integers(PUT, CALL + 1, n, dtype=numpy.int8)
    spot = rng.uniform(50.0, 150.0, n)
    maturity = rng.uniform(0.02, 3.0, n)
    true_vol = rng.uniform(0.05, 1.2, n)
    forward = spot * numpy.exp(RATE * maturity)
    strike = forward * numpy.exp(rng.uniform(-3.0, 3.0, n) * true_vol * numpy.sqrt(maturity))
    price = numpy_reprice(kind, spot, strike, maturity, true_vol)
    return kind, spot, strike, maturity, price, true_vol


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--options", type=positive_int,
                        help="number of options (default: 4194304 on GPU, 8192 in the Python backend)")
    parser.add_argument("--repeats", type=positive_int,
                        help="timed runs per implementation (default: 3 on GPU, 1 in the Python backend)")
    parser.add_argument("--cpu-workers", type=positive_int,
                        help="NumPy worker processes (default: the fastest number measured, "
                             "1 in the Python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()
    if args.options is not None and args.options > 2**31 - 1:
        parser.error("--options must be at most 2147483647")

    backend = init()
    emulated = backend == "python"
    n = args.options or (8192 if emulated else 1 << 22)
    repeats = args.repeats or (1 if emulated else 3)
    book = make_book(n)
    kind, spot, strike, maturity, price, true_vol = book

    start = time.perf_counter()
    implied_vol.prepare()
    compile_ms = 1000 * (time.perf_counter() - start)

    def timed(run):
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        return 1000 * statistics.median(times)

    # NumPy in this process.
    cpu_vol = numpy.empty(n)
    cpu_iterations = numpy.empty(n, dtype=numpy.int32)
    numpy_ms = timed(lambda: numpy_implied_vol(kind, spot, strike, maturity, price,
                                               cpu_vol, cpu_iterations))
    timing = f"NumPy (1 process) {numpy_ms:.1f} ms"

    # NumPy in worker processes, each on slices of the book.
    def open_pool(workers):
        pool = CpuPool(workers, *((n, a.dtype) for a in book[:5]), (n, "float64"), (n, "int32"))
        for shared, a in zip(pool.arrays, book[:5]):
            shared[:] = a
        return pool

    def measure(pool, size):
        start = time.perf_counter()
        pool.map(numpy_slice, n, size)
        return (time.perf_counter() - start,)

    # The pool shares the book and its results: a Docker container has 64 MB
    # of /dev/shm unless run with --shm-size.
    workers = 1
    if shared_memory_fits(sum(a.nbytes for a in book[:5]) + 12 * n):
        workers, (size,) = tune(open_pool, measure, n, (16384, 32768, 65536, 131072, 262144),
                                args.cpu_workers or (1 if emulated else None))
    else:
        timing += ", NumPy on all cores skipped, /dev/shm too small"
    best_cpu_ms = numpy_ms
    same_cpu = True
    if workers > 1:
        with open_pool(workers) as pool:
            pool.map(numpy_slice, n, size)   # start the processes outside the timed runs
            pool_ms = timed(lambda: pool.map(numpy_slice, n, size))
            same_cpu = (numpy.array_equal(pool.arrays[5], cpu_vol)
                        and numpy.array_equal(pool.arrays[6], cpu_iterations))
        best_cpu_ms = min(best_cpu_ms, pool_ms)
        timing += f", NumPy ({workers} processes) {pool_ms:.1f} ms"

    vol = numpy.full(n, numpy.nan)
    iterations = numpy.zeros(n, dtype=numpy.int32)
    if not emulated:
        implied_vol(n, kind, spot, strike, maturity, price, vol, iterations)  # warm up
    gpu_ms = timed(lambda: implied_vol(n, kind, spot, strike, maturity, price, vol, iterations))
    label = "python backend" if emulated else backend.upper()
    timing += f", {label} {gpu_ms:.1f} ms"
    if not emulated:
        timing += f" ({best_cpu_ms / gpu_ms:.1f}x vs fastest NumPy)"

    # The check: every option converged, to its volatility, and reprices.
    converged = bool(numpy.all(iterations < MAX_ITERATIONS)) and bool(numpy.all(iterations > 0))
    vol_error = float(numpy.max(numpy.abs(vol - true_vol)))
    repriced = numpy_reprice(kind, spot, strike, maturity, vol)
    price_error = float(numpy.max(numpy.abs(repriced - price) / spot))
    cpu_error = float(numpy.max(numpy.abs(cpu_vol - true_vol)))
    ok = (converged and same_cpu and vol_error < 1e-8 and cpu_error < 1e-8
          and price_error <= 2 * PRICE_TOL)
    report("implied_vol", ok,
           f"{n:,} options, Newton iterations min {iterations.min()} / "
           f"mean {iterations.mean():.2f} / max {iterations.max()}, "
           f"max vol error {vol_error:.2g}, max repricing error {price_error:.2g} x spot, "
           f"{timing} (median of {repeats}, compile {compile_ms:.0f} ms)")
    show_source(implied_vol)


if __name__ == "__main__":
    main()
