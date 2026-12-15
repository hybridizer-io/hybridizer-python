# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Diffuse heat across a square plate, step by step, with the grid kept on the GPU.

An explicit finite-difference scheme: each step reads the whole grid and
writes the next one, thousands of times over. Given numpy arrays, launch
makes them visible to the GPU for one launch and releases them after it, so
the grid crosses between host and GPU at every step. device_array copies it
to GPU memory once; launch then hands that memory to the kernel as it is,
and the two buffers are swapped by swapping two Python names.

A second kernel reads the same resident grid every few steps and sends back
only one number per column, its peak temperature: device memory is shared by
every kernel it is passed to, and only the small summary leaves the GPU.

The same kernels run three ways -- numpy arrays mapped (launch's default),
numpy arrays copied (arrays="copy"), and device arrays -- and must agree to
the bit. NumPy on the CPU, the plate cut into bands of rows shared between
threads, is timed against them. The plate starts as one sine mode, zero on the edges, which the
discrete scheme multiplies by the same factor at every step: the exact
answer after n steps is known, and checked.

Then a plate with hot discs of several sizes diffuses on the GPU, read back
only at the steps an animation shows, and the frames are written as an
animated PNG, heat_diffusion.png, in the working directory: the small discs
fade first.
"""

import argparse
import math
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import Kernel, cpu_count, init, report, show_source  # noqa: E402

import hybridizer  # noqa: E402
from hybridizer import In, Out, blockDim, blockIdx, threadIdx  # noqa: E402


ALPHA = 0.2      # diffusion number: the explicit scheme is stable up to 0.25
MODE = 4         # half-waves of the initial sine across the plate, per axis
BLOCK = 16

IMAGE = "heat_diffusion.png"
IMAGE_SIDE = 256                  # cells per side of the plate drawn
LAST_STEP = 2500                  # the step the animation ends at, for that side
FRAME_COUNT = 48                  # frames, closer together early, where heat moves fast
# Hot discs on a cold plate, as (centre x, centre y, radius), in plate widths.
DISCS = ((0.27, 0.30, 0.13), (0.72, 0.24, 0.07), (0.74, 0.70, 0.10),
         (0.30, 0.76, 0.045), (0.52, 0.52, 0.025))
# A thermal camera's palette, cold to hot: (temperature, red, green, blue).
PALETTE = ((0.00, 0, 0, 0), (0.20, 40, 0, 110), (0.45, 180, 20, 110),
           (0.65, 240, 90, 10), (0.85, 255, 200, 40), (1.00, 255, 255, 230))


def diffuse(w: int, h: int, alpha: float,
            u: In[NDArray[numpy.float64]], v: NDArray[numpy.float64]):
    x = threadIdx.x + blockIdx.x * blockDim.x
    y = threadIdx.y + blockIdx.y * blockDim.y
    # The edges are held at zero: they are never written, in either buffer.
    if x > 0 and x < w - 1 and y > 0 and y < h - 1:
        v[y, x] = u[y, x] + alpha * (u[y, x - 1] + u[y, x + 1]
                                     + u[y - 1, x] + u[y + 1, x] - 4.0 * u[y, x])


def column_peaks(w: int, h: int, u: In[NDArray[numpy.float64]],
                 peaks: Out[NDArray[numpy.float64]]):
    # One thread per column: neighbouring threads read neighbouring cells.
    x = threadIdx.x + blockIdx.x * blockDim.x
    if x < w:
        peak = 0.0
        for y in range(h):
            peak = max(peak, u[y, x])
        peaks[x] = peak


def initial_plate(side):
    s = numpy.sin(MODE * math.pi * numpy.arange(side) / (side - 1))
    plate = numpy.outer(s, s)
    plate[0, :] = plate[-1, :] = plate[:, 0] = plate[:, -1] = 0.0
    return plate


def decay(side):
    """The factor one step multiplies the sine mode by: the discrete
    Laplacian's eigenvalue for it is -4 sin^2(MODE pi / 2(side - 1)) per axis."""
    return 1.0 - 8.0 * ALPHA * math.sin(MODE * math.pi / (2 * (side - 1))) ** 2


def simulate(step, check, plate, steps, every, resident, arrays="map"):
    """Run `steps` steps from `plate`; answer the final grid, the peak
    temperature seen every `every` steps, and the elapsed seconds -- which,
    with resident=True, include the copy to the GPU and the one back."""
    side = plate.shape[0]
    grid2d = ((side + BLOCK - 1) // BLOCK,) * 2
    grid1d = ((side + 127) // 128, 1)
    peaks = numpy.zeros(side)
    history = []
    start = time.perf_counter()
    if resident:
        u, v = hybridizer.device_array(plate), hybridizer.device_array(plate)
    else:
        u, v = plate.copy(), plate.copy()
    for n in range(1, steps + 1):
        step.launch(grid2d, (BLOCK, BLOCK), (side, side, ALPHA, u, v), arrays=arrays)
        u, v = v, u
        if n % every == 0:
            check.launch(grid1d, (128, 1), (side, side, u, peaks), arrays=arrays)
            history.append(float(peaks.max()))
    final = u.to_host() if resident else u
    seconds = time.perf_counter() - start
    if resident:
        u.free()
        v.free()
    return final, history, seconds


def diffuse_cpu(u, v, rows):
    """The kernel's step on a band of interior rows, written into v in place."""
    a, b = rows.start + 1, rows.stop + 1
    centre = u[a:b, 1:-1]
    out = v[a:b, 1:-1]
    numpy.add(u[a:b, :-2], u[a:b, 2:], out=out)
    out += u[a - 1:b - 1, 1:-1]
    out += u[a + 1:b + 1, 1:-1]
    out -= 4.0 * centre
    out *= ALPHA
    out += centre


def simulate_cpu(pool, band, plate, steps, every):
    """simulate() on the CPU: bands of `band` rows shared between the pool's
    threads. Threads here, not processes: the bands must wait for each other
    after every step, which costs processes more than Python's lock costs
    threads."""
    rows = plate.shape[0] - 2
    bands = [slice(a, min(a + band, rows)) for a in range(0, rows, band)]
    history = []
    start = time.perf_counter()
    u, v = plate.copy(), plate.copy()
    for n in range(1, steps + 1):
        list(pool.map(lambda part: diffuse_cpu(u, v, part), bands))
        u, v = v, u
        if n % every == 0:
            history.append(float(u.max()))
    return u, history, time.perf_counter() - start


def fastest_cpu(plate, every, threads=None):
    """The (threads, band) that runs a few steps fastest on this machine."""
    cores = cpu_count()
    counts = [threads] if threads else sorted({1, max(1, cores // 3),
                                               max(1, 2 * cores // 3), cores})
    measured = {}
    for n in counts:
        with ThreadPoolExecutor(n) as pool:
            for band in (32, 64, 128, 256, 512):
                measured[n, band] = min(simulate_cpu(pool, band, plate, 40, every)[2]
                                        for _ in range(2))
    return min(measured, key=measured.get)


def hot_discs(side):
    y, x = numpy.mgrid[0:side, 0:side] / (side - 1)
    plate = numpy.zeros((side, side))
    for cx, cy, r in DISCS:
        plate[(x - cx) ** 2 + (y - cy) ** 2 <= r * r] = 1.0
    plate[0, :] = plate[-1, :] = plate[:, 0] = plate[:, -1] = 0.0
    return plate


def frames(step, plate, at):
    """Diffuse `plate` and read it back at each step count in `at`. The grid
    stays in device memory from one frame to the next; only the frames come
    back."""
    side = plate.shape[0]
    grid2d = ((side + BLOCK - 1) // BLOCK,) * 2
    u, v = hybridizer.device_array(plate), hybridizer.device_array(plate)
    shots, n = [], 0
    for target in at:
        while n < target:
            step.launch(grid2d, (BLOCK, BLOCK), (side, side, ALPHA, u, v))
            u, v = v, u
            n += 1
        shots.append(u.to_host())
    u.free()
    v.free()
    return shots


def colour(temperature):
    """uint8 RGB triples for temperatures in [0, 1]."""
    t = numpy.clip(temperature, 0.0, 1.0)
    stops = [p[0] for p in PALETTE]
    channels = [numpy.interp(t, stops, [p[c] for p in PALETTE]) for c in (1, 2, 3)]
    return numpy.rint(numpy.stack(channels, axis=-1)).astype(numpy.uint8)


def save_apng(path, shots, delay_ms=80, hold_ms=1200):
    """An animated PNG of the temperature grids `shots`, looping, with
    nothing but the standard library. Each pixel is one byte, an index into
    the palette, on one scale for every frame: cooling shows as well as
    spreading. A viewer that does not animate PNG shows the first frame."""
    height, width = shots[0].shape
    sequence = 0

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0)))
        f.write(chunk(b"acTL", struct.pack(">II", len(shots), 0)))   # 0: loop for ever
        f.write(chunk(b"PLTE", colour(numpy.linspace(0.0, 1.0, 256)).tobytes()))
        for k, shot in enumerate(shots):
            pixels = numpy.rint(numpy.clip(shot, 0.0, 1.0) * 255).astype(numpy.uint8)
            # PNG's "Up" filter, 2: each row as its difference from the one
            # above, modulo 256, which a smooth field turns into near-zeros.
            up = numpy.diff(pixels, axis=0, prepend=numpy.zeros((1, width), numpy.uint8))
            data = zlib.compress(b"".join(b"\x02" + row.tobytes() for row in up), 9)
            delay = hold_ms if k in (0, len(shots) - 1) else delay_ms
            f.write(chunk(b"fcTL", struct.pack(">IIIIIHHBB", sequence, width, height,
                                               0, 0, delay, 1000, 0, 0)))
            sequence += 1
            if k == 0:
                f.write(chunk(b"IDAT", data))      # the first frame is the still image
            else:
                f.write(chunk(b"fdAT", struct.pack(">I", sequence) + data))
                sequence += 1
        f.write(chunk(b"IEND", b""))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", type=positive_int,
                        help="cells per side of the plate (default: 1024, 24 in the python backend)")
    parser.add_argument("--steps", type=positive_int,
                        help="time steps (default: 2000, 20 in the python backend)")
    parser.add_argument("--every", type=positive_int,
                        help="steps between two peak readings (default: 100, 5 in the python backend)")
    parser.add_argument("--cpu-threads", type=positive_int,
                        help="NumPy threads (default: the fastest number measured, "
                             "1 in the Python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    backend = init()
    emulated = backend == "python"
    side = args.side or (24 if emulated else 1024)
    steps = args.steps or (20 if emulated else 2000)
    every = args.every or (5 if emulated else 100)
    if side < 3:
        parser.error("--side must be at least 3")

    plate = initial_plate(side)
    step, check = Kernel(diffuse), Kernel(column_peaks)
    if not emulated:
        # Load the modules and wake the GPU up, outside the timings.
        for resident, arrays in ((False, "map"), (False, "copy"), (True, "map")):
            simulate(step, check, plate, 2, 1, resident, arrays)

    runs = [("numpy mapped", simulate(step, check, plate, steps, every, False, "map")),
            ("numpy copied", simulate(step, check, plate, steps, every, False, "copy")),
            ("device arrays", simulate(step, check, plate, steps, every, True))]

    final, history, _ = runs[-1][1]
    identical = all(numpy.array_equal(final, r[0]) and history == r[1] for _, r in runs)
    threads, band = fastest_cpu(plate, every, args.cpu_threads or (1 if emulated else None))
    with ThreadPoolExecutor(threads) as pool:
        cpu_final, cpu_history, cpu_seconds = simulate_cpu(pool, band, plate, steps, every)
    # The GPU may fuse a multiply and an add, so the CPU agrees to rounding.
    agrees = (numpy.allclose(cpu_final, final, rtol=0.0, atol=1e-12)
              and numpy.allclose(cpu_history, history, rtol=0.0, atol=1e-12))

    factor = decay(side)
    exact = plate * factor ** steps
    error = float(numpy.max(numpy.abs(final - exact)))
    peak0 = float(plate.max())
    peak_error = max(abs(p - peak0 * factor ** (every * (k + 1))) for k, p in enumerate(history))
    # Rounding adds a few ulp per step; the scheme damps rather than grows it.
    tolerance = 1e-14 * steps
    ok = identical and agrees and error <= tolerance and peak_error <= tolerance

    # The animation: a smaller plate, so that the discs visibly spread in a
    # few thousand steps, and steps scaled with the square of its side.
    image_side = 32 if emulated else IMAGE_SIDE
    last = round(LAST_STEP * (image_side / IMAGE_SIDE) ** 2)
    at = [round(last * (k / (FRAME_COUNT - 1)) ** 2) for k in range(FRAME_COUNT)]
    shots = frames(step, hot_discs(image_side), at)
    save_apng(IMAGE, shots)
    # Heat only spreads: no cell gets hotter than the hottest before it, or
    # colder than the edges (the explicit scheme keeps this for alpha <= 1/4).
    peaks = [float(shot.max()) for shot in shots]
    bounded = all(a >= b for a, b in zip(peaks, peaks[1:])) and min(float(s.min()) for s in shots) >= 0.0
    ok = ok and bounded

    resident_seconds = runs[-1][1][2]
    timing = ", ".join("%s %.1f ms" % (name, r[2] * 1e3) for name, r in runs)
    speedup = ", ".join("%.1fx vs %s" % (r[2] / resident_seconds, name.split()[1])
                        for name, r in runs[:-1])
    timing += ", NumPy on the CPU (%d thread%s) %.1f ms" % (
        threads, "s" if threads > 1 else "", cpu_seconds * 1e3)
    speedup += ", %.1fx vs the CPU" % (cpu_seconds / resident_seconds)
    report("heat_diffusion", ok,
           "%dx%d, %d steps, peak read %d times: %s (device arrays %s), %s, "
           "peak %.4f -> %.4f, max |err| vs exact %.1e; %d frames to step %d -> %s%s"
           % (side, side, steps, len(history), timing, speedup,
              "results identical" if identical and agrees else "RESULTS DIFFER",
              peak0, history[-1] if history else peak0, max(error, peak_error),
              len(shots), at[-1], IMAGE,
              "" if bounded else " (A CELL WENT OUT OF BOUNDS)"))
    show_source(step)
    show_source(check)


if __name__ == "__main__":
    main()
