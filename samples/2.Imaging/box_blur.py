# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Blur a greyscale image with a (2r+1) x (2r+1) box filter.

The two nested prange loops distribute the pixels in a single 2D launch.
Each pixel visits its neighbours in order with range, clamping coordinates
at the image boundary with min and max.
"""

import os
import sys
import time

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import report, show_source  # noqa: E402

from hybridizer import parallel, prange  # noqa: E402


@parallel
def box_blur(width: int, height: int, radius, src, dst):
    for y in prange(height):
        for x in prange(width):
            acc = 0.0
            for dy in range(-radius, radius + 1):
                # Clamp to the edge: pixels outside the image repeat the border.
                yy = min(max(y + dy, 0), height - 1)
                for dx in range(-radius, radius + 1):
                    xx = min(max(x + dx, 0), width - 1)
                    acc += src[yy, xx]
            side = 2 * radius + 1
            dst[y, x] = acc / (side * side)


def reference(src, radius):
    padded = numpy.pad(src, radius, mode="edge")
    out = numpy.zeros_like(src)
    h, w = src.shape
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out += padded[dy:dy + h, dx:dx + w]
    return out / (2 * radius + 1) ** 2


def main():
    width, height, radius = 1920, 1080, 3
    src = numpy.random.default_rng(4).random((height, width))
    dst = numpy.zeros_like(src)

    box_blur.prepare()
    start = time.perf_counter()
    box_blur(width, height, radius, src, dst)
    seconds = time.perf_counter() - start

    err = float(numpy.max(numpy.abs(dst - reference(src, radius))))
    report("box_blur", err < 1e-12, "%dx%d, radius %d, max |err| %.2g, %.1f ms"
           % (width, height, radius, err, seconds * 1e3))
    show_source(box_blur)


if __name__ == "__main__":
    main()
