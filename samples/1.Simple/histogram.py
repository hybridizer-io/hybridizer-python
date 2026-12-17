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

Each batch sums its own values first. This takes the number of atomic
adds for the total down from 10 million to about 65 thousand.

Not on Metal: Apple GPUs have no 64-bit atomics, and the total is a float64.
The kernel would be refused when it ran; the sample says so and stops.
"""

import os
import sys
import time

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import init, report, show_source, skip  # noqa: E402

from hybridizer import atomic_add, parallel  # noqa: E402

BINS = 256


@parallel
def histogram(n: int, batches: int, values, bins, total):
    for batch in range(batches):
        acc = 0.0
        # Neighbouring batches read neighbouring values at each step.
        for i in range(batch, n, batches):
            v = values[i]
            atomic_add(bins, int(v * 256.0), 1.0)
            acc += v
        atomic_add(total, 0, acc)


def main():
    if init() == "metal":
        skip("histogram", "Apple GPUs have no 64-bit atomics, and the total "
             "is a float64 (an atomic_add on it is refused)")
    n = 10_000_000
    batches = 1 << 16
    values = numpy.random.default_rng(5).random(n)

    # int32: 10 million values over 256 bins is about 39 thousand each, which
    # an int16 bin could not hold. Every GPU has an atomic add for int32; a
    # narrower dtype would work too, through a compare-and-swap on the word
    # around it.
    bins = numpy.zeros(BINS, dtype=numpy.int32)
    total = numpy.zeros(1, dtype=numpy.float64)

    histogram.prepare()
    start = time.perf_counter()
    histogram(n, batches, values, bins, total)
    seconds = time.perf_counter() - start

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
    show_source(histogram)


if __name__ == "__main__":
    main()
