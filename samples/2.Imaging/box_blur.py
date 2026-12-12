# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Blur a greyscale image with a (2r+1) x (2r+1) box filter.

A stencil: every output pixel reads a neighbourhood of input pixels. Shows a
2D grid over a 2D array, nested loops with range() over negative offsets,
bounds handled by clamping, and min()/max() on the device.
"""

import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import Kernel, report, show_source  # noqa: E402

from hybridizer import blockDim, blockIdx, gridDim, threadIdx  # noqa: E402


def box_blur(width, height, radius, src, dst):
    y = threadIdx.y + blockIdx.y * blockDim.y
    while y < height:
        x = threadIdx.x + blockIdx.x * blockDim.x
        while x < width:
            acc = 0.0
            for dy in range(-radius, radius + 1):
                # Clamp to the edge: pixels outside the image repeat the border.
                yy = min(max(y + dy, 0), height - 1)
                for dx in range(-radius, radius + 1):
                    xx = min(max(x + dx, 0), width - 1)
                    acc += src[yy, xx]
            side = 2 * radius + 1
            dst[y, x] = acc / (side * side)
            x += blockDim.x * gridDim.x
        y += blockDim.y * gridDim.y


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

    k = Kernel(box_blur)
    seconds = k.launch(grid=(64, 64), block=(16, 16),
                       args=(width, height, radius, src, dst))

    err = float(numpy.max(numpy.abs(dst - reference(src, radius))))
    report("box_blur", err < 1e-12, "%dx%d, radius %d, max |err| %.2g, %.1f ms"
           % (width, height, radius, err, seconds * 1e3))
    show_source(k)


if __name__ == "__main__":
    main()
