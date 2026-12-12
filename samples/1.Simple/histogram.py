# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Histogram 10 million values into 256 bins, and total them, in one pass.

What atomics are for. Every thread adds into bins other threads are adding
into at the same moment, so `bins[b] = bins[b] + 1` does not work: the threads
read the same old value and write the same new one, and all but one of the
increments disappear. Measured on an RTX 3060 Ti with 1024 threads and 8 bins,
the plain version kept 8 increments out of 1024 -- every bin read 1 where it
should have read 128.

`atomic_add(a, i, v)` adds to `a[i]` indivisibly and answers what was there
before. It is also what lets a reduction finish on the device: the reduction
sample beside this one writes one partial sum per block and adds the few
hundred of them on the host, where the total below is complete when the kernel
returns.

One atomic per thread for the total rather than one per element: the
grid-stride loop has already folded each thread's share in a register, which
is the difference between 65 thousand atomic adds and 10 million.

Not on Metal: Apple GPUs have no 64-bit atomics, and the total is a float64.
The kernel would be refused when it ran; the sample says so and stops.
"""

import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import Kernel, init, report, show_source, skip  # noqa: E402

from hybridizer import atomic_add, blockDim, blockIdx, gridDim, threadIdx  # noqa: E402

BINS = 256


def histogram(n, values, bins, total):
    i = threadIdx.x + blockIdx.x * blockDim.x
    acc = 0.0
    while i < n:
        v = values[i]
        # int(), because an array index has to be an integer -- as in numpy.
        # The multiplication makes a float, and a float index is refused when
        # the kernel is transcoded.
        atomic_add(bins, int(v * 256.0), 1.0)
        acc += v
        i += blockDim.x * gridDim.x

    atomic_add(total, 0, acc)


def main():
    if init() == "metal":
        skip("histogram", "Apple GPUs have no 64-bit atomics, and the total "
             "is a float64 (an atomic_add on it is refused)")
    n = 10_000_000
    blocks, threads = 256, 256
    values = numpy.random.default_rng(5).random(n)

    # int32: 10 million values over 256 bins is about 39 thousand each, which
    # an int16 bin could not hold. Every GPU has an atomic add for int32; a
    # narrower dtype would work too, through a compare-and-swap on the word
    # around it.
    bins = numpy.zeros(BINS, dtype=numpy.int32)
    total = numpy.zeros(1, dtype=numpy.float64)

    k = Kernel(histogram)
    seconds = k.launch(grid=(blocks, 1), block=(threads, 1),
                       args=(n, values, bins, total))

    wanted = numpy.bincount((values * BINS).astype(numpy.int64), minlength=BINS)
    counts_ok = numpy.array_equal(bins.astype(numpy.int64), wanted)
    kept = int(bins.sum())

    expected = values.sum()
    # Not exact: 65 thousand atomic adds arrive in whatever order the device
    # ran them in, and floating-point addition is not associative.
    total_ok = abs(total[0] - expected) <= 1e-9 * abs(expected)

    report("histogram", counts_ok and total_ok,
           "%d values, %d bins, %d of %d increments kept, "
           "sum %.6f (numpy %.6f), %.1f ms"
           % (n, BINS, kept, n, total[0], expected, seconds * 1e3))
    show_source(k)


if __name__ == "__main__":
    main()
