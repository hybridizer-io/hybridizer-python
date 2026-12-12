# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Add two vectors on the GPU: c[i] = a[i] + b[i].

The first kernel to read. Each thread starts at its global index and strides
by the total number of threads in the grid, so any grid size covers any n --
the "grid-stride loop" that every other sample uses too.
"""

import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import Kernel, report, show_source  # noqa: E402

from hybridizer import blockDim, blockIdx, gridDim, threadIdx  # noqa: E402


def vector_add(n, a, b, c):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        c[i] = a[i] + b[i]
        i += blockDim.x * gridDim.x


def main():
    n = 1 << 20
    a = numpy.random.default_rng(1).random(n)
    b = numpy.random.default_rng(2).random(n)
    c = numpy.zeros(n)

    k = Kernel(vector_add)
    seconds = k.launch(grid=(128, 1), block=(256, 1), args=(n, a, b, c))

    ok = numpy.array_equal(c, a + b)
    report("vector_add", ok, "%d elements in %.1f ms (incl. transfers)" % (n, seconds * 1e3))
    show_source(k)


if __name__ == "__main__":
    main()
