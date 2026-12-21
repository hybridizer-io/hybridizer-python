# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Backtest every short/long moving-average pair on synthetic prices.

Hold one unit when the short average exceeds the long one, otherwise hold
nothing. Today's signal earns the next price change. Each trade costs two
ticks, including the final sale if still holding. Prices and moving averages
are in whole ticks. All pairs start after the longest window is available.
"""

import os
import sys

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import report, show_source, size  # noqa: E402
from numpy_benchmark import compare, options  # noqa: E402

from hybridizer import In, Out, parallel, prange  # noqa: E402


@parallel
def backtest(windows: int, days: int, means: In[NDArray[numpy.int32]],
             changes: In[NDArray[numpy.int32]], pnl: Out[NDArray[numpy.int32]]):
    for slow in prange(windows):
        for fast in prange(slow):
            held = 0
            value = 0
            for day in range(days):
                position = 0
                if means[day, fast] > means[day, slow]:
                    position = 1
                if held != position:
                    value -= 2
                value += position * changes[day]
                held = position
            pnl[slow, fast] = value - 2 * held


def cpu_slice(arrays, rows):
    """Vectorize over days and shorter windows, one long window at a time."""
    means, changes, pnl = arrays
    for slow in range(max(1, rows.start), rows.stop):
        held = means[:, :slow] > means[:, slow, None]
        trades = numpy.count_nonzero(held[1:] != held[:-1], axis=0)
        trades += held[0]
        trades += held[-1]
        gross = (held * changes[:, None]).sum(axis=0, dtype=numpy.int32)
        pnl[slow, :slow] = gross - 2 * trades


def history(windows, days):
    rng = numpy.random.default_rng(42)
    prices = 10000 + rng.integers(-70, 71, days + windows + 1).cumsum()
    # Column zero is the two-day average. Prefix sums stop just after
    # today's close, so no signal can see tomorrow's price.
    prefix = numpy.r_[0, prices.cumsum()]
    widths = numpy.arange(2, windows + 2)
    stops = numpy.arange(windows + 1, windows + 1 + days)[:, None]
    means = (prefix[stops] - prefix[stops - widths]) // widths
    return means.astype(numpy.int32), numpy.diff(prices[windows:]).astype(numpy.int32)


def main():
    args = options(__doc__)
    windows, days = size(384, 12), size(1024, 32)
    means, changes = history(windows, days)
    pnl = numpy.empty((windows, windows), dtype=numpy.int32)
    timing = compare(args, backtest, (windows, days), [means, changes], pnl, cpu_slice,
                     triangle=True)
    # Only the strict lower triangle was written. Ignore the rest even if
    # every strategy lost money.
    slow, fast = numpy.tril_indices(windows, -1)
    results = pnl[slow, fast]
    best = results.argmax()
    report("backtest", True, f"{results.size:,} pairs over {days} days, best {results[best]} ticks "
           f"with {fast[best] + 2} and {slow[best] + 2} days, {timing}")
    show_source(backtest)


if __name__ == "__main__":
    main()
