# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Find the cheapest reorder policy for a synthetic demand history.

Start with 100 units. Each night, pay 1 per unit left, 35 per lost sale and
2,000 per order. If stock falls to or below the reorder point, replenish to
the target before the next day. Every policy sees the same sequence of days.
"""

import os
import sys

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import report, show_source, size  # noqa: E402
from numpy_benchmark import compare, options  # noqa: E402

from hybridizer import In, Out, parallel  # noqa: E402


@parallel(collapse=2)
def inventory(points: int, gaps: int, days: int, demand: In[NDArray[numpy.int32]],
              costs: Out[NDArray[numpy.int32]]):
    for point in range(points):
        for gap in range(gaps):
            # Each thread keeps just the stock and running cost of one policy.
            stock = 100
            cost = 0
            for day in range(days):
                left = stock - int(demand[day])
                cost += max(left, 0) + 35 * max(-left, 0)
                if left <= point:
                    stock = point + gap + 1
                    cost += 2000
                else:
                    stock = left
            costs[point, gap] = cost


def cpu_slice(arrays, rows):
    demand, costs = arrays
    point = numpy.arange(rows.start, rows.stop, dtype=numpy.int32)[:, None]
    target = point + numpy.arange(1, costs.shape[1] + 1, dtype=numpy.int32)
    stock = numpy.full_like(target, 100)
    cost = numpy.zeros_like(target)
    for units in demand:
        stock -= units
        # A negative balance of -k costs 35*k instead of -k.
        cost += stock - 36 * numpy.minimum(stock, 0)
        order = stock <= point
        cost += order * numpy.int32(2000)
        stock = numpy.where(order, target, stock)
    costs[rows] = cost


def main():
    args = options(__doc__)
    n, days = size(256, 12), size(1024, 32)
    demand = numpy.random.default_rng(42).poisson(43, days).astype(numpy.int32)
    demand[::13] += 60
    costs = numpy.empty((n, n), dtype=numpy.int32)
    timing = compare(args, inventory, (n, n, days), [demand], costs, cpu_slice)
    point, gap = numpy.unravel_index(costs.argmin(), costs.shape)
    report("inventory", True, f"{n * n:,} policies over {days} days, minimum cost {costs[point, gap]:,} "
           f"at reorder point {point}, target {point + gap + 1}, {timing}")
    show_source(inventory)


if __name__ == "__main__":
    main()
