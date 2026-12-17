# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Render the Mandelbrot set into a 2D numpy array and save it as an image.

Shows two parallel loops over pixels, a device function using Python's
complex numbers, and a 2D array indexed as img[y, x]. The sample writes
mandelbrot.pgm in the working directory using a plain greyscale format.
"""

import os
import sys
import time

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import report, show_source  # noqa: E402

from hybridizer import parallel  # noqa: E402

MAXITER = 200


def escape_time(cx, cy):
    c = complex(cx, cy)
    z = complex(0.0, 0.0)
    for n in range(MAXITER):
        if z.real * z.real + z.imag * z.imag > 4.0:
            return n
        z = z * z + c
    return MAXITER


@parallel(collapse=2)
def mandelbrot(width: int, height: int, x0, y0, step, img):
    for y in range(height):
        for x in range(width):
            img[y, x] = escape_time(x0 + x * step, y0 + y * step)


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

    mandelbrot.prepare()
    start = time.perf_counter()
    mandelbrot(width, height, x0, y0, step, img)
    seconds = time.perf_counter() - start

    expected = reference(width, height, x0, y0, step)
    wrong = int(numpy.count_nonzero(img != expected))
    save_pgm("mandelbrot.pgm", img)
    report("mandelbrot", wrong == 0, "%dx%d, %d pixels differ from numpy, %.1f ms -> mandelbrot.pgm"
           % (width, height, wrong, seconds * 1e3))
    show_source(mandelbrot)


if __name__ == "__main__":
    main()
