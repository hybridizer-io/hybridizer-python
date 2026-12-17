# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Compute softmax with two parallel loops and a NumPy sum between them.

Subtracting the largest input keeps the exponentials finite. The first
loop must finish before Python can sum all weights. The second loop
uses that sum to turn each weight into a probability.
"""

import math
import os
import sys

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import report, show_source, size

from hybridizer import In, parallel, prange


@parallel
def softmax(x: In[NDArray[numpy.float64]]):
    n: int = len(x)
    weights: NDArray[numpy.float64] = numpy.empty(n)
    if n == 0:
        return weights

    largest: float = float(x.max())
    for i in prange(n):
        weights[i] = math.exp(x[i] - largest)

    total: float = float(weights.sum())
    for i in prange(n):
        weights[i] = weights[i] / total
    return weights


def main():
    n = size(1 << 20, 4096)
    x = numpy.random.default_rng(42).normal(1000.0, 3.0, n)
    probabilities = softmax(x)
    expected = numpy.exp(x - x.max())
    expected /= expected.sum()
    error = numpy.max(numpy.abs(probabilities - expected))
    total = probabilities.sum()
    report("softmax", error < 1e-12 and abs(total - 1.0) < 1e-12,
           f"{n} probabilities, sum {total:.12f}, max |err| {error:.2g}")
    show_source(softmax)


if __name__ == "__main__":
    main()
