# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Compute the symmetric covariance matrix of daily asset returns.

Each pair of assets belongs to one iteration of the lower triangle.
That iteration writes both symmetric entries. The diagonal contains the
sample variance of each asset.
"""

import os
import sys

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import report, show_source, size

from hybridizer import In, Out, parallel, prange


@parallel
def covariance(returns):
    days: int = returns.shape[0]
    assets: int = returns.shape[1]
    if days < 2:
        raise ValueError("Sample covariance needs at least two observations")
    centered: In[NDArray[numpy.float64]] = returns - returns.mean(axis=0)
    result: Out[NDArray[numpy.float64]] = numpy.empty((assets, assets))

    for i in prange(assets):
        for j in prange(i + 1):
            total = 0.0
            for day in range(days):
                total += centered[day, i] * centered[day, j]
            value = total / (days - 1)
            result[i, j] = value
            if i != j:
                result[j, i] = value
    return result


def main():
    assets = size(513, 25)
    returns = numpy.random.default_rng(42).normal(0.0, 0.02, (252, assets))
    actual = covariance(returns)
    expected = numpy.cov(returns, rowvar=False)
    error = numpy.max(numpy.abs(actual - expected))
    report("covariance", error < 1e-14 and numpy.array_equal(actual, actual.T),
           f"{assets} assets, {assets * (assets + 1) // 2} pairs, max |err| {error:.2g}")
    show_source(covariance)


if __name__ == "__main__":
    main()
