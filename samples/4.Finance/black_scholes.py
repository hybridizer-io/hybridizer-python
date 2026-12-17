# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Price a book of European calls and puts with the Black-Scholes formula.

Python allocates the two result arrays once per call. prange distributes
the options across the GPU, then Python returns both arrays. The device
code uses math.log, sqrt, exp and erf and calls the helper norm_cdf.
"""

import math
import os
import sys
import time

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import report, show_source  # noqa: E402

from hybridizer import parallel, prange  # noqa: E402


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@parallel
def black_scholes(n: int, r: float, sigma: float,
                  spot: NDArray[numpy.float64], strike: NDArray[numpy.float64],
                  maturity: NDArray[numpy.float64]):
    call: NDArray[numpy.float64] = numpy.empty(n)
    put: NDArray[numpy.float64] = numpy.empty(n)
    for i in prange(n):
        s = spot[i]
        k = strike[i]
        t = maturity[i]
        vol_sqrt_t = sigma * math.sqrt(t)
        d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        discount = k * math.exp(-r * t)
        call[i] = s * norm_cdf(d1) - discount * norm_cdf(d2)
        put[i] = discount * norm_cdf(-d2) - s * norm_cdf(-d1)
    return call, put


def reference(r, sigma, spot, strike, maturity):
    """The same formula on the CPU, one option at a time."""
    erf = numpy.vectorize(math.erf)

    def cdf(x):
        return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))

    vol_sqrt_t = sigma * numpy.sqrt(maturity)
    d1 = (numpy.log(spot / strike) + (r + 0.5 * sigma * sigma) * maturity) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    discount = strike * numpy.exp(-r * maturity)
    return spot * cdf(d1) - discount * cdf(d2), discount * cdf(-d2) - spot * cdf(-d1)


def main():
    n = 1 << 18
    r, sigma = 0.02, 0.30
    rng = numpy.random.default_rng(6)
    spot = rng.uniform(50.0, 150.0, n)
    strike = rng.uniform(50.0, 150.0, n)
    maturity = rng.uniform(0.1, 5.0, n)

    black_scholes.prepare()
    start = time.perf_counter()
    call, put = black_scholes(n, r, sigma, spot, strike, maturity)
    seconds = time.perf_counter() - start

    ref_call, ref_put = reference(r, sigma, spot, strike, maturity)
    err = max(float(numpy.max(numpy.abs(call - ref_call))),
              float(numpy.max(numpy.abs(put - ref_put))))
    # Put-call parity holds whatever the model: C - P = S - K e^(-rT).
    parity = float(numpy.max(numpy.abs(call - put - (spot - strike * numpy.exp(-r * maturity)))))
    report("black_scholes", err < 1e-9 and parity < 1e-9,
           f"{n} options, max |err| {err:.2g}, put-call parity {parity:.2g}, "
           f"{seconds * 1e3:.1f} ms incl. allocation")
    show_source(black_scholes)


if __name__ == "__main__":
    main()
