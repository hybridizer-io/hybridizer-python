# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Ray-march four spheres on a checkered floor, with soft shadows.

Each pixel is one GPU thread running render(), a scalar Python function:
sphere tracing through a signed distance field until the ray hits a surface
or leaves the scene, then a second march toward the light for the shadow.
Rays take different numbers of steps and different branches (sky, lit,
facing away from the light, in shadow). render(), the distance field and the
material it calls are device functions. A device function returns one
scalar, so render() writes the pixel's colour into the image and returns
the number of steps.

NumPy cannot run render() on arrays, so the algorithm is written again for
it: every ray still marching advances one step per pass over the image, and
the rays that have finished are dropped from the arrays after each pass.
render() itself runs in CPython on evenly spaced rows, to estimate its time
for the whole image. --single transcodes the kernel in single precision,
which only Metal implements. The sample writes raymarch.ppm, a plain colour
image, in the working directory.
"""

import argparse
import math
import os
import statistics
import sys
import time
import warnings

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import CpuPool, init, report, show_source, size, tune  # noqa: E402

import hybridizer  # noqa: E402
from hybridizer import parallel  # noqa: E402


# The scene: spheres (centre, radius, colour) on the plane y = 0.
S0_X, S0_Y, S0_Z, S0_R = 0.0, 1.0, 0.0, 1.0
S1_X, S1_Y, S1_Z, S1_R = -2.1, 0.6, -0.6, 0.6
S2_X, S2_Y, S2_Z, S2_R = 1.9, 0.5, -1.1, 0.5
S3_X, S3_Y, S3_Z, S3_R = -0.7, 0.3, -1.9, 0.3
S0_RED, S0_GREEN, S0_BLUE = 0.90, 0.30, 0.20
S1_RED, S1_GREEN, S1_BLUE = 0.25, 0.55, 0.90
S2_RED, S2_GREEN, S2_BLUE = 0.95, 0.80, 0.30
S3_RED, S3_GREEN, S3_BLUE = 0.30, 0.80, 0.40
FLOOR_LIGHT, FLOOR_DARK = 0.80, 0.30

MAX_STEPS = 200        # primary ray
MAX_SHADOW_STEPS = 100
EPSILON = 0.001        # a ray closer than this to a surface has hit it
FAR = 40.0             # beyond this the ray has left the scene
SHADOW_FAR = 12.0
SOFTNESS = 12.0        # larger is a harder shadow edge
NORMAL_STEP = 0.001
FOG = 400.0            # distance squared at which fog reaches half


def _unit(x, y, z):
    n = math.sqrt(x * x + y * y + z * z)
    return x / n, y / n, z / n


# Camera and light, computed once here; a kernel folds module-level numbers.
EYE_X, EYE_Y, EYE_Z = 0.0, 1.7, -6.0
FWD_X, FWD_Y, FWD_Z = _unit(0.0 - EYE_X, 0.7 - EYE_Y, 0.0 - EYE_Z)
RIGHT_X, RIGHT_Y, RIGHT_Z = _unit(FWD_Z, 0.0, -FWD_X)
UP_X = FWD_Y * RIGHT_Z - FWD_Z * RIGHT_Y
UP_Y = FWD_Z * RIGHT_X - FWD_X * RIGHT_Z
UP_Z = FWD_X * RIGHT_Y - FWD_Y * RIGHT_X
FOCAL = 1.8
LIGHT_X, LIGHT_Y, LIGHT_Z = _unit(-0.6, 0.8, -0.4)


def sphere(px, py, pz, cx, cy, cz, r):
    dx = px - cx
    dy = py - cy
    dz = pz - cz
    return math.sqrt(dx * dx + dy * dy + dz * dz) - r


def scene(px, py, pz):
    """Distance from a point to the nearest surface."""
    d = py
    d = min(d, sphere(px, py, pz, S0_X, S0_Y, S0_Z, S0_R))
    d = min(d, sphere(px, py, pz, S1_X, S1_Y, S1_Z, S1_R))
    d = min(d, sphere(px, py, pz, S2_X, S2_Y, S2_Z, S2_R))
    d = min(d, sphere(px, py, pz, S3_X, S3_Y, S3_Z, S3_R))
    return d


def material(px, py, pz):
    """Which surface is nearest: 0 to 3 for the spheres, 4 for the floor."""
    m = 4
    d = py
    s = sphere(px, py, pz, S0_X, S0_Y, S0_Z, S0_R)
    if s < d:
        m, d = 0, s
    s = sphere(px, py, pz, S1_X, S1_Y, S1_Z, S1_R)
    if s < d:
        m, d = 1, s
    s = sphere(px, py, pz, S2_X, S2_Y, S2_Z, S2_R)
    if s < d:
        m, d = 2, s
    s = sphere(px, py, pz, S3_X, S3_Y, S3_Z, S3_R)
    if s < d:
        m = 3
    return m


def render(x, y, width, height, img):
    """Write the colour of pixel (x, y) into img; return the steps it took."""
    u = (2.0 * x + 1.0 - width) / height
    v = (height - 2.0 * y - 1.0) / height
    dx = FWD_X * FOCAL + RIGHT_X * u + UP_X * v
    dy = FWD_Y * FOCAL + RIGHT_Y * u + UP_Y * v
    dz = FWD_Z * FOCAL + RIGHT_Z * u + UP_Z * v
    inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
    dx, dy, dz = dx * inv, dy * inv, dz * inv

    # The sky: lighter toward the horizon.
    sky = max(dy, 0.0)
    sr, sg, sb = 0.85 - 0.45 * sky, 0.90 - 0.35 * sky, 1.0 - 0.1 * sky
    r, g, b = sr, sg, sb

    # The march: sphere tracing from the eye, until the ray hits a surface
    # (hit is then its distance) or leaves the scene.
    t = 0.0
    hit = -1.0
    steps = 0
    while steps < MAX_STEPS:
        d = scene(EYE_X + dx * t, EYE_Y + dy * t, EYE_Z + dz * t)
        steps += 1
        if d < EPSILON:
            hit = t
            break
        t += d
        if t > FAR:
            break

    if hit >= 0.0:
        px, py, pz = EYE_X + dx * hit, EYE_Y + dy * hit, EYE_Z + dz * hit
        # The normal: the gradient of the distance field, from four samples.
        h = NORMAL_STEP
        na = scene(px + h, py - h, pz - h)
        nb = scene(px - h, py - h, pz + h)
        nc = scene(px - h, py + h, pz - h)
        ne = scene(px + h, py + h, pz + h)
        nx = na - nb - nc + ne
        ny = nc + ne - na - nb
        nz = nb + ne - na - nc
        inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx * inv, ny * inv, nz * inv
        m = material(px, py, pz)
        if m == 0:
            ar, ag, ab = S0_RED, S0_GREEN, S0_BLUE
        elif m == 1:
            ar, ag, ab = S1_RED, S1_GREEN, S1_BLUE
        elif m == 2:
            ar, ag, ab = S2_RED, S2_GREEN, S2_BLUE
        elif m == 3:
            ar, ag, ab = S3_RED, S3_GREEN, S3_BLUE
        else:
            check = (int(math.floor(px)) + int(math.floor(pz))) & 1
            ar = FLOOR_LIGHT if check == 0 else FLOOR_DARK
            ag, ab = ar, ar
        diffuse = nx * LIGHT_X + ny * LIGHT_Y + nz * LIGHT_Z
        lit = 0.0
        if diffuse > 0.0:
            # The shadow: march toward the light, starting a little off the
            # surface, or the shadow ray hits it at once.
            qx, qy, qz = px + nx * 0.01, py + ny * 0.01, pz + nz * 0.01
            light = 1.0
            s = 0.0
            count = 0
            while count < MAX_SHADOW_STEPS:
                d = scene(qx + LIGHT_X * s, qy + LIGHT_Y * s, qz + LIGHT_Z * s)
                count += 1
                if d < EPSILON:
                    light = 0.0
                    break
                if s > 0.0:
                    light = min(light, SOFTNESS * d / s)
                s += d
                if s > SHADOW_FAR:
                    break
            lit = diffuse * light
            steps += count
        shade = 0.15 + 0.1 * ny + 0.8 * lit
        fog = hit * hit / (hit * hit + FOG)
        r = ar * shade * (1.0 - fog) + sr * fog
        g = ag * shade * (1.0 - fog) + sg * fog
        b = ab * shade * (1.0 - fog) + sb * fog
    img[y, x, 0] = math.sqrt(min(r, 1.0))
    img[y, x, 1] = math.sqrt(min(g, 1.0))
    img[y, x, 2] = math.sqrt(min(b, 1.0))
    return steps


@parallel(collapse=2)
def raymarch(width: int, height: int, img: NDArray[numpy.float32], steps: NDArray[numpy.int32]):
    for y in range(height):
        for x in range(width):
            steps[y, x] = render(x, y, width, height, img)


# The same algorithm in NumPy, for checking and for timing the CPU. Each
# function takes arrays of points or directions and mirrors, operation for
# operation, the scalar function or the part of render() of the same name, so
# that in double precision both round alike.

SPHERES = ((S0_X, S0_Y, S0_Z, S0_R), (S1_X, S1_Y, S1_Z, S1_R),
           (S2_X, S2_Y, S2_Z, S2_R), (S3_X, S3_Y, S3_Z, S3_R))


def sphere_numpy(px, py, pz, cx, cy, cz, r):
    dx = px - cx
    dy = py - cy
    dz = pz - cz
    return numpy.sqrt(dx * dx + dy * dy + dz * dz) - r


def scene_numpy(px, py, pz):
    d = py
    for cx, cy, cz, r in SPHERES:
        d = numpy.minimum(d, sphere_numpy(px, py, pz, cx, cy, cz, r))
    return d


def material_numpy(px, py, pz):
    m = numpy.full(len(px), 4)
    d = py
    for i, (cx, cy, cz, r) in enumerate(SPHERES):
        s = sphere_numpy(px, py, pz, cx, cy, cz, r)
        closer = s < d
        m[closer] = i
        d = numpy.where(closer, s, d)
    return m


def normal_numpy(px, py, pz):
    h = NORMAL_STEP
    a = scene_numpy(px + h, py - h, pz - h)
    b = scene_numpy(px - h, py - h, pz + h)
    c = scene_numpy(px - h, py + h, pz - h)
    e = scene_numpy(px + h, py + h, pz + h)
    nx = a - b - c + e
    ny = c + e - a - b
    nz = b + e - a - c
    inv = 1.0 / numpy.sqrt(nx * nx + ny * ny + nz * nz)
    return nx * inv, ny * inv, nz * inv


def march_numpy(dx, dy, dz):
    """Every ray advances one step per pass; finished rays leave the arrays."""
    hit = numpy.full(len(dx), -1.0)
    steps = numpy.zeros(len(dx), dtype=numpy.int32)
    lane = numpy.arange(len(dx))
    t = numpy.zeros(len(dx))
    count = 0
    while len(lane) and count < MAX_STEPS:
        d = scene_numpy(EYE_X + dx * t, EYE_Y + dy * t, EYE_Z + dz * t)
        count += 1
        steps[lane] = count
        done = d < EPSILON
        hit[lane[done]] = t[done]
        t = t + d
        done |= t > FAR
        if done.any():
            keep = ~done
            lane, t, dx, dy, dz = lane[keep], t[keep], dx[keep], dy[keep], dz[keep]
    return hit, steps


def shadow_numpy(px, py, pz):
    light = numpy.ones(len(px))
    steps = numpy.zeros(len(px), dtype=numpy.int32)
    lane = numpy.arange(len(px))
    t = numpy.zeros(len(px))
    left = numpy.ones(len(px))
    count = 0
    while len(lane) and count < MAX_SHADOW_STEPS:
        h = scene_numpy(px + LIGHT_X * t, py + LIGHT_Y * t, pz + LIGHT_Z * t)
        count += 1
        steps[lane] = count
        blocked = h < EPSILON
        away = t > 0.0
        left = numpy.where(away, numpy.minimum(left, SOFTNESS * h / numpy.where(away, t, 1.0)), left)
        left[blocked] = 0.0
        light[lane] = left
        t = t + h
        done = blocked | (t > SHADOW_FAR)
        if done.any():
            keep = ~done
            lane, t, left = lane[keep], t[keep], left[keep]
            px, py, pz = px[keep], py[keep], pz[keep]
    return light, steps


def render_numpy(rows, width, height):
    """The colours and steps of the pixels of `rows`, as float64 and int32."""
    y, x = numpy.meshgrid(numpy.arange(rows.start, rows.stop, dtype=numpy.float64),
                          numpy.arange(width, dtype=numpy.float64), indexing="ij")
    x, y = x.ravel(), y.ravel()
    u = (2.0 * x + 1.0 - width) / height
    v = (height - 2.0 * y - 1.0) / height
    dx = FWD_X * FOCAL + RIGHT_X * u + UP_X * v
    dy = FWD_Y * FOCAL + RIGHT_Y * u + UP_Y * v
    dz = FWD_Z * FOCAL + RIGHT_Z * u + UP_Z * v
    inv = 1.0 / numpy.sqrt(dx * dx + dy * dy + dz * dz)
    dx, dy, dz = dx * inv, dy * inv, dz * inv

    sky = numpy.maximum(dy, 0.0)
    sr, sg, sb = 0.85 - 0.45 * sky, 0.90 - 0.35 * sky, 1.0 - 0.1 * sky
    rgb = numpy.stack([sr, sg, sb], axis=1)
    t, steps = march_numpy(dx, dy, dz)

    on = numpy.flatnonzero(t >= 0.0)
    t, dx, dy, dz = t[on], dx[on], dy[on], dz[on]
    px, py, pz = EYE_X + dx * t, EYE_Y + dy * t, EYE_Z + dz * t
    nx, ny, nz = normal_numpy(px, py, pz)
    m = material_numpy(px, py, pz)
    albedo = numpy.array([(S0_RED, S0_GREEN, S0_BLUE), (S1_RED, S1_GREEN, S1_BLUE),
                          (S2_RED, S2_GREEN, S2_BLUE), (S3_RED, S3_GREEN, S3_BLUE),
                          (FLOOR_LIGHT,) * 3, (FLOOR_DARK,) * 3])
    check = (numpy.floor(px).astype(numpy.int64) + numpy.floor(pz).astype(numpy.int64)) & 1
    a = albedo[numpy.where(m == 4, 4 + check, m)]
    diffuse = nx * LIGHT_X + ny * LIGHT_Y + nz * LIGHT_Z
    lit = numpy.zeros(len(on))
    facing = numpy.flatnonzero(diffuse > 0.0)
    light, shadow_steps = shadow_numpy(px[facing] + nx[facing] * 0.01,
                                       py[facing] + ny[facing] * 0.01,
                                       pz[facing] + nz[facing] * 0.01)
    lit[facing] = diffuse[facing] * light
    steps[on[facing]] += shadow_steps
    shade = 0.15 + 0.1 * ny + 0.8 * lit
    fog = t * t / (t * t + FOG)
    for k, s in enumerate((sr, sg, sb)):
        rgb[on, k] = a[:, k] * shade * (1.0 - fog) + s[on] * fog
    return (numpy.sqrt(numpy.minimum(rgb, 1.0)).reshape(len(rows), width, 3),
            steps.reshape(len(rows), width))


def render_rows(arrays, part, width, height):
    """A CpuPool task: the rows `part` of the image, into shared memory."""
    img, steps = render_numpy(range(part.start, part.stop), width, height)
    arrays[0][part] = img
    arrays[1][part] = steps


def save_ppm(path, img):
    rgb = numpy.clip(255.0 * img + 0.5, 0, 255).astype(numpy.uint8)
    with open(path, "wb") as f:
        f.write(b"P6 %d %d 255\n" % (img.shape[1], img.shape[0]))
        f.write(rgb.tobytes())


def median_ms(run, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--width", type=positive_int,
                        help="image width (default: 640 on GPU, 160 in the Python backend)")
    parser.add_argument("--height", type=positive_int,
                        help="image height (default: 400 on GPU, 100 in the Python backend)")
    parser.add_argument("--single", action="store_true",
                        help="transcode the kernel in single precision (Metal only; "
                             "elsewhere the kernel runs in double and the result line says so)")
    parser.add_argument("--repeats", type=positive_int,
                        help="timed runs per implementation (default: 3 on GPU, 1 in the Python backend)")
    parser.add_argument("--cpu-workers", type=positive_int,
                        help="NumPy worker processes (default: the fastest number measured, "
                             "1 in the Python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    backend = init()
    emulated = backend == "python"
    width = args.width or size(640, 160)
    height = args.height or size(400, 100)
    repeats = args.repeats or (1 if emulated else 3)
    img = numpy.zeros((height, width, 3), dtype=numpy.float32)
    steps = numpy.zeros((height, width), dtype=numpy.int32)

    start = time.perf_counter()
    if args.single:
        # @parallel has no precision option: transcode the function it
        # generates, .lowered, and launch it on the grid @parallel would use,
        # 16 x 16 threads per block and at most 256 blocks per axis.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", hybridizer.PrecisionWarning)
            kernel = hybridizer.compile(hybridizer.processfunction(raymarch.lowered, precision="single"))
        single = not any(issubclass(w.category, hybridizer.PrecisionWarning) for w in caught)
        grid = (min(256, (width + 15) // 16), min(256, (height + 15) // 16))

        def gpu_render():
            nonlocal kernel
            kernel = hybridizer.launch(kernel, *grid, 1, 16, 16, 1, 0, 0, width, height, img, steps)
    else:
        raymarch.prepare()
        single = False

        def gpu_render():
            raymarch(width, height, img, steps)
    compile_ms = 1000 * (time.perf_counter() - start)

    # NumPy, one process: the reference image, and the first CPU timing.
    expected = None

    def numpy_render():
        nonlocal expected
        expected = render_numpy(range(height), width, height)

    numpy_ms = median_ms(numpy_render, repeats)
    expected_img, expected_steps = expected
    timing = f"NumPy (1 process) {numpy_ms:.1f} ms"

    # NumPy in processes, each rendering bands of rows.
    def open_pool(n):
        return CpuPool(n, ((height, width, 3), "float32"), ((height, width), "int32"))

    def measure(pool, rows):
        start = time.perf_counter()
        pool.map(render_rows, height, rows, width, height)
        return (time.perf_counter() - start,)

    workers, (rows,) = tune(open_pool, measure, height, (4, 8, 16),
                            args.cpu_workers or (1 if emulated else None))
    best_cpu_ms = numpy_ms
    if workers > 1:
        with open_pool(workers) as pool:
            measure(pool, rows)         # start the processes outside the timed runs
            pool_ms = median_ms(lambda: measure(pool, rows), repeats)
            same_cpu = numpy.array_equal(pool.arrays[0], expected_img.astype(numpy.float32))
            same_cpu &= numpy.array_equal(pool.arrays[1], expected_steps)
        best_cpu_ms = min(best_cpu_ms, pool_ms)
        timing += f", NumPy ({workers} processes) {pool_ms:.1f} ms"
    else:
        same_cpu = True

    # The scalar function itself in CPython, on evenly spaced rows, scaled to
    # the whole image. It must give NumPy's results to the bit.
    sampled = range(0, height, max(1, height // 16))
    cpython_img = numpy.zeros((height, width, 3))    # float64, like Python's floats
    cpython_steps = numpy.zeros((height, width), dtype=numpy.int32)
    start = time.perf_counter()
    for y in sampled:
        for x in range(width):
            cpython_steps[y, x] = render(x, y, width, height, cpython_img)
    cpython_ms = 1000 * (time.perf_counter() - start) * height / len(sampled)
    same_cpu &= numpy.array_equal(cpython_img[sampled], expected_img[sampled])
    same_cpu &= numpy.array_equal(cpython_steps[sampled], expected_steps[sampled])
    timing = f"CPython (1 thread, from {len(sampled)} rows) {cpython_ms:,.0f} ms, " + timing

    if not emulated:
        gpu_render()                    # warm up the GPU
    img.fill(-1.0)
    gpu_ms = median_ms(gpu_render, repeats)
    label = "python backend" if emulated else backend.upper()
    timing += f", {label} {gpu_ms:.1f} ms"
    if not emulated:
        timing += f" ({best_cpu_ms / gpu_ms:.1f}x vs fastest CPU)"

    # In double precision the GPU computes what NumPy does, to the bit, unless
    # its compiler contracts a multiply and an add (CUDA, HIP); a ray grazing a
    # surface can then take another step. In single precision a pixel may be
    # off by one level of the 8-bit image.
    tolerance = 1.0 / 255 if single else 1e-6
    error = numpy.abs(img - expected_img.astype(numpy.float32)).max(axis=2)
    off = int(numpy.count_nonzero(error > tolerance))
    moved = int(numpy.count_nonzero(steps != expected_steps))
    ok = same_cpu and off <= img.size // 3 // 1000

    save_ppm("raymarch.ppm", img)
    precision = "single" if single else "double"
    if args.single and not single:
        precision += f" (single is not implemented on {backend})"
    report("raymarch", ok,
           f"{width}x{height}, {precision}, steps per pixel {steps.min()}/{steps.mean():.1f}/{steps.max()} "
           f"(min/mean/max), {off} pixels differ from NumPy by more than {tolerance:.2g} "
           f"(max {error.max():.2g}), {moved} step counts differ, {timing} "
           f"(median of {repeats}, compile {compile_ms:.0f} ms) -> raymarch.ppm")
    if args.single:
        if args.source:
            print("\n----- %s source generated for raymarch, single precision -----" % backend)
            print(kernel["source"])
    else:
        show_source(raymarch)


if __name__ == "__main__":
    main()
