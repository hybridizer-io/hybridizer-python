# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Price a book of European calls and puts with the Black-Scholes formula.

One thread per option. Shows Python's math module on the device (log, sqrt,
exp and erf map to the GPU's own functions, or to the software double's on
Metal), a device function
returning a float, and scalar parameters annotated `r: float` so they are
passed as plain doubles rather than boxed values.
"""

import math
import os
import sys

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import Kernel, report, show_source  # noqa: E402

from hybridizer import blockDim, blockIdx, gridDim, threadIdx  # noqa: E402


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes(n: int, r: float, sigma: float,
                  spot: NDArray[numpy.float64], strike: NDArray[numpy.float64],
                  maturity: NDArray[numpy.float64],
                  call: NDArray[numpy.float64], put: NDArray[numpy.float64]):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        s = spot[i]
        k = strike[i]
        t = maturity[i]
        vol_sqrt_t = sigma * math.sqrt(t)
        d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        discount = k * math.exp(-r * t)
        call[i] = s * norm_cdf(d1) - discount * norm_cdf(d2)
        put[i] = discount * norm_cdf(-d2) - s * norm_cdf(-d1)
        i += blockDim.x * gridDim.x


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
    call = numpy.zeros(n)
    put = numpy.zeros(n)

    k = Kernel(black_scholes)
    seconds = k.launch(grid=(256, 1), block=(256, 1),
                       args=(n, r, sigma, spot, strike, maturity, call, put))

    ref_call, ref_put = reference(r, sigma, spot, strike, maturity)
    err = max(float(numpy.max(numpy.abs(call - ref_call))),
              float(numpy.max(numpy.abs(put - ref_put))))
    # Put-call parity holds whatever the model: C - P = S - K e^(-rT).
    parity = float(numpy.max(numpy.abs(call - put - (spot - strike * numpy.exp(-r * maturity)))))
    report("black_scholes", err < 1e-9 and parity < 1e-9,
           "%d options, max |err| %.2g, put-call parity %.2g, %.1f ms" % (n, err, parity, seconds * 1e3))
    show_source(k)


if __name__ == "__main__":
    main()
