# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Render the Mandelbrot set into a 2D numpy array and save it as an image.

Shows a 2D grid (threadIdx.y / blockIdx.y), a device function called from
the kernel, Python's complex numbers on the device, and a 2D array indexed
img[y, x]. The image is written as mandelbrot.pgm next to the working
directory -- a plain greyscale format any viewer opens, so no imaging library
is needed.
"""

import os
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import Kernel, report, show_source  # noqa: E402

from hybridizer import blockDim, blockIdx, gridDim, threadIdx  # noqa: E402

MAXITER = 200


def escape_time(cx, cy):
    c = complex(cx, cy)
    z = complex(0.0, 0.0)
    for n in range(MAXITER):
        if z.real * z.real + z.imag * z.imag > 4.0:
            return n
        z = z * z + c
    return MAXITER


def mandelbrot(width, height, x0, y0, step, img):
    y = threadIdx.y + blockIdx.y * blockDim.y
    while y < height:
        x = threadIdx.x + blockIdx.x * blockDim.x
        while x < width:
            img[y, x] = escape_time(x0 + x * step, y0 + y * step)
            x += blockDim.x * gridDim.x
        y += blockDim.y * gridDim.y


def reference(width, height, x0, y0, step):
    """The same iteration, vectorized with numpy, for checking."""
    xs = x0 + numpy.arange(width) * step
    ys = y0 + numpy.arange(height) * step
    c = xs[None, :] + 1j * ys[:, None]
    z = numpy.zeros_like(c)
    out = numpy.full(c.shape, MAXITER, dtype=numpy.int32)
    done = numpy.zeros(c.shape, dtype=bool)
    for n in range(MAXITER):
        escaped = ~done & (z.real * z.real + z.imag * z.imag > 4.0)
        out[escaped] = n
        done |= escaped
        z = numpy.where(done, z, z * z + c)
    return out


def save_pgm(path, img):
    shade = (255 * (1.0 - img / float(MAXITER))).astype(numpy.uint8)
    with open(path, "wb") as f:
        f.write(b"P5 %d %d 255\n" % (img.shape[1], img.shape[0]))
        f.write(shade.tobytes())


def main():
    width, height = 1024, 768
    step = 3.0 / width
    x0, y0 = -2.1, -height * step / 2
    img = numpy.zeros((height, width), dtype=numpy.int32)

    k = Kernel(mandelbrot)
    seconds = k.launch(grid=(32, 32), block=(16, 16),
                       args=(width, height, x0, y0, step, img))

    expected = reference(width, height, x0, y0, step)
    wrong = int(numpy.count_nonzero(img != expected))
    save_pgm("mandelbrot.pgm", img)
    report("mandelbrot", wrong == 0, "%dx%d, %d pixels differ from numpy, %.1f ms -> mandelbrot.pgm"
           % (width, height, wrong, seconds * 1e3))
    show_source(k)


if __name__ == "__main__":
    main()
