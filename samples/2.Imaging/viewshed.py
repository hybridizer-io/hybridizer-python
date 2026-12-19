# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Map the ground visible from an 85 m tower on a synthetic landscape.

Trace one sightline per pixel, aiming two metres above the ground. Sample
the nearest grid point at each step along the longer axis. The first ridge
above the line ends that pixel's loop. Save the visible area in green in
viewshed.ppm.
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
def viewshed(height: int, width: int, terrain: In[NDArray[numpy.int32]],
             visible: Out[NDArray[numpy.int32]]):
    for y in range(height):
        for x in range(width):
            ox = width // 2
            oy = height // 2
            eye = int(terrain[oy, ox]) + 85
            rise = int(terrain[y, x]) + 2 - eye
            steps = max(abs(x - ox), abs(y - oy))
            clear = 1
            for k in range(1, steps):
                ix = (ox * (steps - k) + x * k + steps // 2) // steps
                iy = (oy * (steps - k) + y * k + steps // 2) // steps
                # Cross multiplication keeps even a grazing ray exact.
                if (int(terrain[iy, ix]) - eye) * steps > rise * k:
                    clear = 0
                    break
            visible[y, x] = clear


def cpu_slice(arrays, rows):
    """Move all active rays one step, dropping finished and blocked rays."""
    terrain, visible = arrays
    h, w = terrain.shape
    ox, oy = w // 2, h // 2
    eye = terrain[oy, ox] + 85
    y, x = numpy.indices(terrain[rows].shape, dtype=numpy.int32)
    dx = x.ravel() - ox
    dy = y.ravel() + rows.start - oy
    rise = terrain[rows].ravel() + 2 - eye
    steps = numpy.maximum(abs(dx), abs(dy))
    clear = numpy.ones_like(steps)
    active = numpy.arange(steps.size, dtype=numpy.int32)
    for k in range(1, int(steps.max())):
        active = active[steps[active] > k]
        if active.size == 0:
            break
        s = steps[active]
        ix = ox + (dx[active] * k + s // 2) // s
        iy = oy + (dy[active] * k + s // 2) // s
        blocked = (terrain[iy, ix] - eye) * s > rise[active] * k
        clear[active[blocked]] = 0
        active = active[~blocked]
    visible[rows] = clear.reshape(y.shape)


def hills(side):
    y, x = numpy.mgrid[-1:1:side * 1j, -1:1:side * 1j]
    z = 25 * numpy.sin(x * 11 + y * 4) + 10 * numpy.cos(y * 18) + 5 * numpy.sin(x * 31 - y * 39)
    for a, b, radius, height in [
        (0.25, 0.25, 0.19, 150), (-0.29, 0.17, 0.13, 145),
        (0.05, -0.38, 0.14, 130), (-0.47, -0.22, 0.21, 180),
        (0.58, -0.16, 0.19, 140), (-0.24, 0.72, 0.24, 210),
        (0.60, 0.56, 0.25, 180), (-0.04, -0.78, 0.23, 160),
    ]:
        z += height * numpy.exp(-((x - a)**2 + (y - b)**2) / radius**2)
    return z.round().astype(numpy.int32)


def save_map(terrain, visible):
    dy, dx = numpy.gradient(terrain)
    shade = 0.7 + 0.3 * numpy.tanh((dx - dy) / 5)
    colors = numpy.where(visible[:, :, None], [56, 245, 191], [64, 92, 122])
    rgb = (colors * shade[:, :, None]).astype(numpy.uint8)
    y, x = numpy.indices(terrain.shape)
    h, w = terrain.shape
    rgb[(x - w // 2)**2 + (y - h // 2)**2 <= 9] = [255, 199, 81]
    with open("viewshed.ppm", "wb") as stream:
        stream.write(f"P6 {w} {h} 255\n".encode("ascii"))
        stream.write(rgb.tobytes())


def main():
    args = options(__doc__)
    side = size(384, 32)
    terrain = hills(side)
    visible = numpy.empty_like(terrain)
    timing = compare(args, viewshed, (side, side), [terrain], visible, cpu_slice)
    save_map(terrain, visible)
    report("viewshed", True, f"{visible.sum():,} of {visible.size:,} points visible, "
           f"{timing} -> viewshed.ppm")
    show_source(viewshed)


if __name__ == "__main__":
    main()
