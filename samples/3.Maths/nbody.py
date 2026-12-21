# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Collide two star clusters, every pair of stars summed on the GPU at every step.

A direct-sum gravitational N-body simulation: at each step the acceleration
of every body is the sum of the pulls of all the others, n * n terms,
softened so that close pairs do not blow up. Written as two plain loops,
one over the bodies the GPU distributes and one over the bodies each of them
sums, it needs no memory besides the bodies themselves. NumPy has to
broadcast instead: pos[None, :, :] - pos[:, None, :] is an n x n x 3 array of
differences, followed by n x n arrays of distances and weights. At 16,384
bodies that one difference array is 6.4 GB, so NumPy computes the forces on
bands of bodies at a time, which is what the CPU timing does, the bands
shared between threads.

The positions, velocities and accelerations are device arrays: they are
copied to the GPU once and stay there for the whole run. A leapfrog step is
two launches -- drift moves the bodies, accelerate sums the forces and
finishes the velocities -- and only the frames of the animation come back.

Apple GPUs have no double-precision unit, so on Metal a float is a software
double by default. --single runs the simulation in float32 arrays, and asks
for single-precision arithmetic: @parallel has no precision option, so the
kernels' lowered loops are transcoded with processfunction(...,
precision="single") and launched on the grid @parallel would use. A
float64 annotation is refused in single precision, so accelerate is written
twice, the second annotated float32. Only Metal implements single precision:
elsewhere the kernels compute in double from float32 arrays, and the result
line says so.

The GPU is checked against NumPy, in the same precision, after a short run;
the full run against physics: the total momentum does not move, and the
total energy stays within a stated bound. The frames are written as an
animated PNG, nbody.png, in the working directory.
"""

import argparse
import math
import os
import struct
import sys
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import cpu_count, init, report, show_source  # noqa: E402

import hybridizer  # noqa: E402
from hybridizer import In, Out, parallel  # noqa: E402


# Units where G = 1. Two Plummer spheres of mass 0.5 and scale radius 0.25,
# 2.4 apart, approaching at 0.6 and off-centre by 0.5: they meet about
# 250 steps in and pass through each other, stretched by the encounter.
CLUSTER_MASS = 0.5
CLUSTER_RADIUS = 0.25
SEPARATION = 2.4
IMPACT = 0.5
APPROACH = 0.6
SOFTENING = 0.05
DT = 0.01
SEED = 2024

CHECK_STEPS = 10                  # the short run compared with NumPy
ENERGY_BOUND = 1e-3               # |E - E0| / |E0|, over the whole run
THREADS, BLOCKS = 128, 256        # @parallel's grid for one loop

IMAGE = "nbody.png"
IMAGE_SIDE = 256                  # pixels per side
VIEW = 1.6                        # half the width of the picture, in length units
FRAME_COUNT = 48
# Star counts per pixel, faint to bright: (level, red, green, blue).
PALETTE = ((0.00, 0, 0, 0), (0.25, 20, 25, 90), (0.50, 70, 100, 210),
           (0.75, 190, 200, 255), (1.00, 255, 250, 235))


@parallel
def accelerate(n: int, soft2: float, kick: float, pos: In[NDArray[numpy.float64]],
               mass: In[NDArray[numpy.float64]], vel: NDArray[numpy.float64],
               acc: Out[NDArray[numpy.float64]], phi: Out[NDArray[numpy.float64]]):
    # Each body sums the pull of every body, its own included: its distance
    # to itself is zero, so it adds no force, and the softening keeps it finite.
    for i in range(n):
        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        ax = 0.0
        ay = 0.0
        az = 0.0
        potential = 0.0
        for j in range(n):
            dx = pos[j, 0] - xi
            dy = pos[j, 1] - yi
            dz = pos[j, 2] - zi
            inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz + soft2)
            pull = mass[j] * inv
            potential += pull
            pull *= inv * inv
            ax += pull * dx
            ay += pull * dy
            az += pull * dz
        acc[i, 0] = ax
        acc[i, 1] = ay
        acc[i, 2] = az
        # The potential at body i, less the term of body i itself.
        phi[i] = mass[i] / math.sqrt(soft2) - potential
        # The second half-kick of the step.
        vel[i, 0] = vel[i, 0] + kick * ax
        vel[i, 1] = vel[i, 1] + kick * ay
        vel[i, 2] = vel[i, 2] + kick * az


@parallel
def accelerate_single(n: int, soft2: float, kick: float, pos: In[NDArray[numpy.float32]],
                      mass: In[NDArray[numpy.float32]], vel: NDArray[numpy.float32],
                      acc: Out[NDArray[numpy.float32]], phi: Out[NDArray[numpy.float32]]):
    # accelerate, line for line, on float32 arrays.
    for i in range(n):
        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        ax = 0.0
        ay = 0.0
        az = 0.0
        potential = 0.0
        for j in range(n):
            dx = pos[j, 0] - xi
            dy = pos[j, 1] - yi
            dz = pos[j, 2] - zi
            inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz + soft2)
            pull = mass[j] * inv
            potential += pull
            pull *= inv * inv
            ax += pull * dx
            ay += pull * dy
            az += pull * dz
        acc[i, 0] = ax
        acc[i, 1] = ay
        acc[i, 2] = az
        phi[i] = mass[i] / math.sqrt(soft2) - potential
        vel[i, 0] = vel[i, 0] + kick * ax
        vel[i, 1] = vel[i, 1] + kick * ay
        vel[i, 2] = vel[i, 2] + kick * az


@parallel
def drift(n: int, dt: float, kick: float, pos, vel, acc: In):
    # The first half-kick, then the move. Six multiply-adds a body: the
    # arrays are left untyped, so the one kernel takes float64 and float32.
    for i in range(n):
        for k in range(3):
            v = vel[i, k] + kick * acc[i, k]
            vel[i, k] = v
            pos[i, k] = pos[i, k] + dt * v


class SinglePrecision(object):
    """What kernel(n, ...) does, in single precision: its lowered loop
    transcoded with precision="single", compiled once, and launched over
    range(n) on the grid @parallel would choose. Where single precision is
    not implemented, processfunction warns with PrecisionWarning and the
    kernel computes in double; .double says so, instead of the warning."""

    def __init__(self, kernel):
        self.__name__ = kernel.__name__
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", hybridizer.PrecisionWarning)
            transcoded = hybridizer.processfunction(kernel.lowered, precision="single")
            self._compiled = hybridizer.compile(transcoded)
        self.double = False
        for w in caught:
            if issubclass(w.category, hybridizer.PrecisionWarning):
                self.double = True
            else:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        self.source = transcoded.get("source", "")

    def __call__(self, n, *args):
        blocks = min(BLOCKS, (n + THREADS - 1) // THREADS)
        self._compiled = hybridizer.launch(self._compiled, blocks, 1, 1, THREADS, 1, 1,
                                           0, 0, n, *args)


def plummer(rng, n):
    """n bodies of a Plummer sphere in equilibrium, centred on the origin
    (Aarseth, Henon and Wielen, 1974), cut at about ten scale radii."""
    def directions(count):
        z = rng.uniform(-1.0, 1.0, count)
        angle = rng.uniform(0.0, 2.0 * math.pi, count)
        s = numpy.sqrt(1.0 - z * z)
        return numpy.stack([s * numpy.cos(angle), s * numpy.sin(angle), z], axis=1)

    r = CLUSTER_RADIUS / numpy.sqrt(rng.uniform(0.0, 0.99, n) ** (-2.0 / 3.0) - 1.0)
    # Speeds as a fraction q of the escape speed, drawn from q^2 (1 - q^2)^3.5
    # by rejection.
    q = numpy.empty(n)
    todo = numpy.arange(n)
    while len(todo):
        x = rng.uniform(0.0, 1.0, len(todo))
        accept = rng.uniform(0.0, 0.1, len(todo)) < x * x * (1.0 - x * x) ** 3.5
        q[todo[accept]] = x[accept]
        todo = todo[~accept]
    speed = q * numpy.sqrt(2.0 * CLUSTER_MASS / numpy.sqrt(r * r + CLUSTER_RADIUS ** 2))
    return r[:, None] * directions(n), speed[:, None] * directions(n)


def two_clusters(n, dtype):
    """Positions, velocities and masses of two clusters on a collision
    course, in the centre-of-mass frame."""
    rng = numpy.random.default_rng(SEED)
    half = n // 2
    p1, v1 = plummer(rng, half)
    p2, v2 = plummer(rng, n - half)
    p1 += (-SEPARATION / 2, -IMPACT / 2, 0.0)
    p2 += (SEPARATION / 2, IMPACT / 2, 0.0)
    v1 += (APPROACH / 2, 0.0, 0.0)
    v2 += (-APPROACH / 2, 0.0, 0.0)
    pos, vel = numpy.vstack([p1, p2]), numpy.vstack([v1, v2])
    mass = numpy.concatenate([numpy.full(half, CLUSTER_MASS / half),
                              numpy.full(n - half, CLUSTER_MASS / (n - half))])
    pos -= mass @ pos / mass.sum()
    vel -= mass @ vel / mass.sum()
    return pos.astype(dtype), vel.astype(dtype), mass.astype(dtype)


def simulate(bodies, steps, at, kernels):
    """`steps` leapfrog steps on the GPU, with the bodies in device memory
    throughout. Answer (positions, velocities, accelerations, potentials) at
    each step count in `at`, and the elapsed seconds, which include copying
    the bodies to the GPU and every frame back."""
    step_forces, step_drift = kernels
    pos0, vel0, mass0 = bodies
    n = len(mass0)
    soft2 = SOFTENING * SOFTENING
    start = time.perf_counter()
    pos, vel, mass = (hybridizer.device_array(a) for a in (pos0, vel0, mass0))
    acc = hybridizer.device_empty(pos0.shape, pos0.dtype)
    phi = hybridizer.device_empty(mass0.shape, mass0.dtype)
    frames = []
    step_forces(n, soft2, 0.0, pos, mass, vel, acc, phi)
    for step in range(steps + 1):
        if step:
            step_drift(n, DT, 0.5 * DT, pos, vel, acc)
            step_forces(n, soft2, 0.5 * DT, pos, mass, vel, acc, phi)
        if step in at:
            frames.append((pos.to_host(), vel.to_host(), acc.to_host(), phi.to_host()))
    seconds = time.perf_counter() - start
    for array in (pos, vel, mass, acc, phi):
        array.free()
    return frames, seconds


def accelerate_cpu(pos, mass, soft2, kick, vel, acc, phi, rows):
    """accelerate on a band of bodies: (band, n, 3) differences, not (n, n, 3)."""
    d = pos[None, :, :] - pos[rows, None, :]
    r2 = numpy.einsum("ijk,ijk->ij", d, d)
    r2 += soft2
    inv = numpy.sqrt(r2, out=r2)
    numpy.divide(1.0, inv, out=inv)
    pull = mass * inv
    phi[rows] = mass[rows] / math.sqrt(soft2) - pull.sum(axis=1)
    pull *= inv
    pull *= inv
    acc[rows] = numpy.einsum("ij,ijk->ik", pull, d)
    vel[rows] += kick * acc[rows]


def simulate_cpu(pool, band, bodies, steps, at):
    """simulate() with NumPy, the forces on bands of `band` bodies shared
    between the pool's threads, which NumPy lets run in parallel."""
    pos, vel, mass = (a.copy() for a in bodies)
    n = len(mass)
    soft2 = SOFTENING * SOFTENING
    acc, phi = numpy.empty_like(pos), numpy.empty_like(mass)
    bands = [slice(a, min(a + band, n)) for a in range(0, n, band)]

    def forces(kick):
        list(pool.map(lambda rows: accelerate_cpu(pos, mass, soft2, kick, vel, acc, phi, rows),
                      bands))

    frames = []
    start = time.perf_counter()
    forces(0.0)
    for step in range(steps + 1):
        if step:
            vel += 0.5 * DT * acc
            pos += DT * vel
            forces(0.5 * DT)
        if step in at:
            frames.append((pos.copy(), vel.copy(), acc.copy(), phi.copy()))
    return frames, time.perf_counter() - start


def fastest_cpu(bodies, threads=None):
    """The (threads, band) that runs a few steps fastest on this machine."""
    cores = cpu_count()
    counts = [threads] if threads else sorted({1, max(1, cores // 3),
                                               max(1, 2 * cores // 3), cores})
    n = len(bodies[2])
    measured = {}
    for count in counts:
        with ThreadPoolExecutor(count) as pool:
            for band in sorted({min(b, n) for b in (16, 32, 64, 128, 256)}):
                measured[count, band] = min(simulate_cpu(pool, band, bodies, 2, ())[1]
                                            for _ in range(2))
    return min(measured, key=measured.get)


def momentum(frame, mass):
    return mass.astype(numpy.float64) @ frame[1].astype(numpy.float64)


def energy(frame, mass):
    """Kinetic plus potential energy, summed in double whatever the run's precision."""
    _, vel, _, phi = (a.astype(numpy.float64) for a in frame)
    m = mass.astype(numpy.float64)
    return 0.5 * m @ (vel * vel).sum(axis=1) + 0.5 * m @ phi


def difference(frame, reference):
    """The largest difference between two frames, relative to the largest
    value of each quantity."""
    return max(float(numpy.abs(a.astype(numpy.float64) - b).max() / numpy.abs(b).max())
               for a, b in zip(frame, reference))


def picture(pos):
    """A palette index per pixel: the bodies seen from above, counted per
    pixel, slightly blurred, on a logarithmic scale."""
    scale = IMAGE_SIDE / (2.0 * VIEW)
    x = numpy.floor((pos[:, 0] + VIEW) * scale).astype(numpy.int64)
    y = numpy.floor((VIEW - pos[:, 1]) * scale).astype(numpy.int64)
    inside = (x >= 0) & (x < IMAGE_SIDE) & (y >= 0) & (y < IMAGE_SIDE)
    counts = numpy.zeros((IMAGE_SIDE + 2, IMAGE_SIDE + 2))
    numpy.add.at(counts, (y[inside] + 1, x[inside] + 1), 1.0)
    # Each body spread over 3 x 3 pixels, centre-weighted.
    counts = (counts[:-2] + 2.0 * counts[1:-1] + counts[2:]) / 4.0
    counts = (counts[:, :-2] + 2.0 * counts[:, 1:-1] + counts[:, 2:]) / 4.0
    return numpy.log1p(16.0 * counts)


def colour(level):
    """uint8 RGB triples for levels in [0, 1]."""
    stops = [p[0] for p in PALETTE]
    channels = [numpy.interp(level, stops, [p[c] for p in PALETTE]) for c in (1, 2, 3)]
    return numpy.rint(numpy.stack(channels, axis=-1)).astype(numpy.uint8)


def save_apng(path, shots, delay_ms=60, hold_ms=1200):
    """An animated PNG of the brightness grids `shots`, looping, with nothing
    but the standard library: one byte per pixel, an index into the palette,
    on one scale for every frame. A viewer that does not animate PNG shows the
    first frame."""
    height, width = shots[0].shape
    top = max(float(s.max()) for s in shots) or 1.0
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
            pixels = numpy.rint(numpy.clip(shot / top, 0.0, 1.0) * 255).astype(numpy.uint8)
            # PNG's "Up" filter, 2: each row as its difference from the one above.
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
    parser.add_argument("--bodies", type=positive_int,
                        help="bodies, half in each cluster "
                             "(default: 512, 128 in the python backend)")
    parser.add_argument("--steps", type=positive_int,
                        help="time steps of %g (default: 400, 40 in the python backend)" % DT)
    parser.add_argument("--single", action="store_true",
                        help="float32 arrays and single-precision arithmetic (Metal only; "
                             "elsewhere float32 arrays, double arithmetic)")
    parser.add_argument("--cpu-threads", type=positive_int,
                        help="NumPy threads (default: the fastest number measured, "
                             "1 in the Python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    backend = init()
    emulated = backend == "python"
    n = args.bodies or (128 if emulated else 512)
    steps = args.steps or (40 if emulated else 400)
    if n < 2:
        parser.error("--bodies must be at least 2")
    check = min(CHECK_STEPS, steps)

    if args.single:
        dtype = numpy.float32
        kernels = (SinglePrecision(accelerate_single), SinglePrecision(drift))
        precision = ("single" if not kernels[0].double
                     else "float32 arrays, double arithmetic (no single precision on %s)" % backend)
    else:
        dtype = numpy.float64
        kernels = (accelerate.prepare(), drift.prepare())
        precision = "double"
    bodies = two_clusters(n, dtype)
    mass = bodies[2]
    if not emulated:
        # Load the modules and wake the GPU up, outside the timings.
        simulate(bodies, 2, (), kernels)

    # A short run against NumPy in the same precision. NumPy adds the n terms
    # of each sum in another order, so the two agree to rounding.
    gpu_check = simulate(bodies, check, (0, check), kernels)[0]
    threads, band = fastest_cpu(bodies, args.cpu_threads or (1 if emulated else None))
    with ThreadPoolExecutor(threads) as pool:
        cpu_check = simulate_cpu(pool, band, bodies, check, (0, check))[0]
        error = max(difference(g, c) for g, c in zip(gpu_check, cpu_check))
        # The full run, timed on both, read back at each frame of the animation.
        at = sorted({round(steps * k / (FRAME_COUNT - 1)) for k in range(FRAME_COUNT)})
        frames, gpu_seconds = simulate(bodies, steps, set(at), kernels)
        cpu_seconds = simulate_cpu(pool, band, bodies, steps, set(at))[1]

    # float32 keeps 24 bits, and each sum adds n terms' rounding.
    double = dtype == numpy.float64
    tolerance = 1e-12 if double else 1e-4
    momentum_bound = 1e-12 if double else 1e-5
    # The momentum against the sum of |m v|, which does not cancel.
    p0 = momentum(frames[0], mass)
    scale = float(mass.astype(numpy.float64)
                  @ numpy.abs(frames[0][1].astype(numpy.float64)).sum(axis=1))
    momentum_drift = max(float(numpy.abs(momentum(f, mass) - p0).max()) for f in frames) / scale
    e0 = energy(frames[0], mass)
    energy_drift = max(abs(energy(f, mass) - e0) for f in frames) / abs(e0)
    ok = error <= tolerance and momentum_drift <= momentum_bound and energy_drift <= ENERGY_BOUND

    save_apng(IMAGE, [picture(f[0]) for f in frames])

    itemsize = numpy.dtype(dtype).itemsize
    report("nbody", ok,
           "%s bodies, %d steps, %s: device arrays %.1f ms, NumPy on the CPU (%d thread%s, "
           "bands of %d) %.1f ms, %.1fx vs the CPU; the kernels allocate nothing, NumPy "
           "unchunked would allocate %s MB of n x n x 3 differences; after %d steps max "
           "rel. diff vs NumPy %.1e; momentum drift %.1e (bound %g), energy drift %.1e "
           "(bound %g); %d frames to step %d -> %s"
           % (format(n, ","), steps, precision, gpu_seconds * 1e3, threads,
              "s" if threads > 1 else "", band, cpu_seconds * 1e3, cpu_seconds / gpu_seconds,
              format(n * n * 3 * itemsize / 1e6, ",.1f"), check, error, momentum_drift,
              momentum_bound, energy_drift, ENERGY_BOUND, len(frames), at[-1], IMAGE))
    for kernel in kernels:
        show_source(kernel)


if __name__ == "__main__":
    main()
