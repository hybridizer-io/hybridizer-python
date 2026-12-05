# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Sum a large array: each block folds its share through shared memory.

The pattern a GPU reduction is built from. Every thread first accumulates a
private partial sum over a grid-stride loop, then the block halves its 256
partials in shared memory until one is left, with a barrier between steps.
Each block writes one number; the few hundred block results are summed on
the host.
"""

import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import Kernel, report, show_source  # noqa: E402

from hybridizer import blockDim, blockIdx, gridDim, shared, syncthreads, threadIdx  # noqa: E402


def block_sums(n, a, partial):
    # The size of a shared array has to be a literal: it is fixed when the
    # kernel is compiled. Launch with exactly this many threads per block.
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
        syncthreads()  # outside the if: every thread must reach it
        s = s // 2

    if t == 0:
        partial[blockIdx.x] = buf[0]


def main():
    n = 10_000_000
    blocks, threads = 256, 256
    a = numpy.random.default_rng(3).random(n)
    partial = numpy.zeros(blocks)

    k = Kernel(block_sums)
    seconds = k.launch(grid=(blocks, 1), block=(threads, 1), args=(n, a, partial))
    total = partial.sum()

    expected = a.sum()
    ok = abs(total - expected) <= 1e-9 * abs(expected)
    report("reduction", ok, "sum of %d = %.6f (numpy %.6f) in %.1f ms"
           % (n, total, expected, seconds * 1e3))
    show_source(k)


if __name__ == "__main__":
    main()
