# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Add two vectors on the GPU: c[i] = a[i] + b[i].

Each iteration writes its own element. @parallel distributes the loop
across the GPU. vector_add.__wrapped__ runs the same loop in Python.
"""

import os
import sys
import time

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import report, show_source  # noqa: E402

from hybridizer import parallel  # noqa: E402


@parallel
def vector_add(n: int, a, b, c):
    for i in range(n):
        c[i] = a[i] + b[i]


def main():
    n = 1 << 20
    a = numpy.random.default_rng(1).random(n)
    b = numpy.random.default_rng(2).random(n)
    c = numpy.zeros(n)

    vector_add.prepare()
    start = time.perf_counter()
    vector_add(n, a, b, c)
    seconds = time.perf_counter() - start

    ok = numpy.array_equal(c, a + b)
    report("vector_add", ok, "%d elements in %.1f ms (incl. transfers)" % (n, seconds * 1e3))
    show_source(vector_add)


if __name__ == "__main__":
    main()
