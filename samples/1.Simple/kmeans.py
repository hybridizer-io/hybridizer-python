# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Cluster 2 million points with Lloyd's k-means, GPU and NumPy in one function.

Each iteration assigns every point to its nearest centroid, then moves each
centroid to the mean of its points. In `kmeans` the assignment is a prange
over the points: each point runs a plain loop over the centroids and keeps
the nearest with `if distance < best_distance`. The update between two
assignments is ordinary NumPy (bincount), and so is the test that stops the
loop once no point changes cluster. Both sit in the same function, which
returns the labels, the centroids and the inertia of every iteration: no
separate kernels, no launch calls.

The loop over centroids stores nothing per pair. Written with NumPy arrays,
the assignment needs the distance from every point to every centroid at
once: an n x k matrix (256 MB at 2 M points and 16 clusters), or n x k x d
(2 GB) for the differences broadcast over the coordinates. The NumPy
reference therefore works in chunks of points, in bands shared between
threads, in the faster of two forms, measured here with the number of
threads: the squared differences added one coordinate at a time, or
|x|^2 - 2 x.c + |c|^2, whose x.c is a matrix product done by BLAS. Its
update is the same NumPy code as in `kmeans`.

Both start from the same centroids and run the same number of iterations.
The first form adds the same numbers in the same order as the GPU loop; the
BLAS form rounds differently, which can only change the label of a point
equally near two centroids. The arithmetic is float64: `@parallel` has no
single-precision option, and on a Mac that makes the assignment run in
software FP64. An update with atomic_add on the GPU would need 64-bit
atomics on these float64 sums, which Apple GPUs do not have.
"""

import argparse
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import cpu_count, init, report, show_source  # noqa: E402

from hybridizer import In, parallel, prange  # noqa: E402


CHUNK = 16384     # points per chunk of the NumPy reference: a 2 MB distance matrix


@parallel
def kmeans(points: In[NDArray[numpy.float64]], initial: In[NDArray[numpy.float64]],
           iterations: int):
    n: int = points.shape[0]
    dims: int = points.shape[1]
    k: int = initial.shape[0]
    centroids: NDArray[numpy.float64] = initial.copy()
    labels: NDArray[numpy.int32] = numpy.full(n, -1, dtype=numpy.int32)
    previous: NDArray[numpy.int32] = numpy.full(n, -1, dtype=numpy.int32)
    nearest: NDArray[numpy.float64] = numpy.empty(n)
    inertia = []
    moved = n
    for _ in range(iterations):
        # Keep the last labels to count the points that move; the new ones
        # go into the other array.
        previous, labels = labels, previous
        # On the GPU: the nearest centroid of each point.
        for i in prange(n):
            best = 0
            best_distance = math.inf
            for c in range(k):
                distance = 0.0
                for d in range(dims):
                    gap = points[i, d] - centroids[c, d]
                    distance += gap * gap
                if distance < best_distance:
                    best_distance = distance
                    best = c
            labels[i] = best
            nearest[i] = best_distance
        # In NumPy: the inertia, the new centroids, and whether to go on.
        inertia.append(float(nearest.sum()))
        moved = int(numpy.count_nonzero(labels != previous))
        counts = numpy.bincount(labels, minlength=k)
        sums = numpy.empty((k, dims))
        for axis in range(dims):
            sums[:, axis] = numpy.bincount(labels, weights=points[:, axis], minlength=k)
        # A centroid that lost all its points stays where it was.
        centroids = numpy.where(counts[:, None] > 0,
                                sums / numpy.maximum(counts, 1)[:, None], centroids)
        if moved == 0:
            break
    return labels, centroids, inertia, moved


def nearest_by_differences(points, norms, centroids, labels, nearest, chunk):
    """The NumPy assignment, chunk by chunk: squared differences added one
    coordinate at a time, in the order the GPU loop adds them. `norms` is
    not used."""
    rows = numpy.arange(chunk)
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        distances = (block[:, 0, None] - centroids[:, 0]) ** 2
        for axis in range(1, points.shape[1]):
            gap = block[:, axis, None] - centroids[:, axis]
            gap *= gap
            distances += gap
        best = distances.argmin(axis=1)
        labels[start:start + chunk] = best
        nearest[start:start + chunk] = distances[rows[:len(block)], best]


def nearest_by_blas(points, norms, centroids, labels, nearest, chunk):
    """The NumPy assignment, chunk by chunk: |x|^2 - 2 x.c + |c|^2, with x.c
    a matrix product. `norms` holds |x|^2, computed once."""
    rows = numpy.arange(chunk)
    centroid_norms = (centroids * centroids).sum(axis=1)
    scaled = -2.0 * centroids.T
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        distances = block @ scaled
        distances += centroid_norms
        distances += norms[start:start + chunk, None]
        best = distances.argmin(axis=1)
        labels[start:start + chunk] = best
        nearest[start:start + chunk] = distances[rows[:len(block)], best]


def assigner(pool, threads, form, points, norms, chunk):
    """The assignment on the CPU: the points cut into one band per thread,
    each band done by `form`, chunk by chunk. Threads rather than processes:
    the matrix product, the arithmetic and argmin release Python's lock."""
    n = len(points)
    part = -(-n // threads)
    bands = [slice(a, a + part) for a in range(0, n, part)]

    def assign(centroids, labels, nearest):
        list(pool.map(lambda rows: form(points[rows], norms[rows], centroids,
                                        labels[rows], nearest[rows], chunk), bands))
    return assign


def fastest_cpu(points, norms, initial, chunk, threads=None):
    """The (threads, form) that makes one assignment fastest on this machine,
    and the seconds measured for each form with that many threads."""
    cores = cpu_count()
    counts = [threads] if threads else sorted({1, max(1, cores // 3),
                                               max(1, 2 * cores // 3), cores})
    labels, nearest = numpy.empty(len(points), dtype=numpy.int32), numpy.empty(len(points))
    measured = {}
    for count in counts:
        with ThreadPoolExecutor(count) as pool:
            for form in (nearest_by_differences, nearest_by_blas):
                assign = assigner(pool, count, form, points, norms, chunk)
                runs = []
                for _ in range(2):
                    start = time.perf_counter()
                    assign(initial, labels, nearest)
                    runs.append(time.perf_counter() - start)
                measured[count, form] = min(runs)
    count, form = min(measured, key=measured.get)
    return count, form, {f: measured[count, f] for f in (nearest_by_differences, nearest_by_blas)}


def kmeans_numpy(points, initial, iterations, assign):
    """kmeans with the assignment done by assign(centroids, labels, nearest)
    on the CPU; the rest is the same NumPy code."""
    n, dims = points.shape
    k = initial.shape[0]
    centroids = initial.copy()
    labels = numpy.full(n, -1, dtype=numpy.int32)
    previous = numpy.full(n, -1, dtype=numpy.int32)
    nearest = numpy.empty(n)
    inertia = []
    moved = n
    for _ in range(iterations):
        previous, labels = labels, previous
        assign(centroids, labels, nearest)
        inertia.append(float(nearest.sum()))
        moved = int(numpy.count_nonzero(labels != previous))
        counts = numpy.bincount(labels, minlength=k)
        sums = numpy.empty((k, dims))
        for axis in range(dims):
            sums[:, axis] = numpy.bincount(labels, weights=points[:, axis], minlength=k)
        centroids = numpy.where(counts[:, None] > 0,
                                sums / numpy.maximum(counts, 1)[:, None], centroids)
        if moved == 0:
            break
    return labels, centroids, inertia, moved


def blobs(n, dims, clusters, rng):
    """n points around `clusters` random centres, overlapping enough for
    Lloyd's algorithm to need several iterations."""
    centres = rng.uniform(-10.0, 10.0, (clusters, dims))
    return centres[rng.integers(clusters, size=n)] + rng.normal(0.0, 3.0, (n, dims))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--points", type=positive_int,
                        help="points to cluster (default: 2000000, 2000 in the python backend)")
    parser.add_argument("--dims", type=positive_int, default=8,
                        help="coordinates per point (default: 8)")
    parser.add_argument("--clusters", type=positive_int, default=16,
                        help="clusters, k (default: 16)")
    parser.add_argument("--iterations", type=positive_int,
                        help="most iterations; fewer if no point changes cluster "
                             "(default: 10, 3 in the python backend)")
    parser.add_argument("--chunk", type=positive_int, default=CHUNK,
                        help="points per chunk of the NumPy reference (default: %d)" % CHUNK)
    parser.add_argument("--cpu-threads", type=positive_int,
                        help="NumPy threads for the assignment (default: the fastest number "
                             "measured, 1 in the python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    emulated = init() == "python"
    n = args.points or (2000 if emulated else 2_000_000)
    iterations = args.iterations or (3 if emulated else 10)
    k, dims = args.clusters, args.dims
    if k > n:
        parser.error("--clusters cannot exceed --points")

    rng = numpy.random.default_rng(7)
    points = blobs(n, dims, k, rng)
    initial = points[rng.choice(n, k, replace=False)]

    kmeans.prepare()
    kmeans(points, initial, 1)              # wakes the GPU up, outside the timing
    start = time.perf_counter()
    labels, centroids, inertia, moved = kmeans(points, initial, iterations)
    gpu_seconds = time.perf_counter() - start

    # The fastest NumPy form and number of threads on this machine.
    norms = numpy.einsum("ij,ij->i", points, points)
    threads, form, measured = fastest_cpu(points, norms, initial, args.chunk,
                                          args.cpu_threads or (1 if emulated else None))
    with ThreadPoolExecutor(threads) as pool:
        assign = assigner(pool, threads, form, points, norms, args.chunk)
        start = time.perf_counter()
        ref_labels, ref_centroids, ref_inertia, ref_moved = kmeans_numpy(
            points, initial, iterations, assign)
        cpu_seconds = time.perf_counter() - start

    # The same labels, except perhaps for a point equally near two centroids,
    # which the BLAS form's rounding can send to the other one.
    ties = int(numpy.count_nonzero(labels != ref_labels))
    error = float(numpy.max(numpy.abs(centroids - ref_centroids)))
    same_path = len(inertia) == len(ref_inertia) and moved == ref_moved
    inertia_error = (max(abs(a - b) / b for a, b in zip(inertia, ref_inertia))
                     if same_path else math.inf)
    # Lloyd's algorithm never increases the inertia; allow for rounding.
    decreasing = all(b <= a * (1.0 + 1e-12) for a, b in zip(inertia, inertia[1:]))
    ok = (same_path and decreasing and ties <= 2 and inertia_error < 1e-9
          and error < (1e-9 if ties == 0 else 1e-3))

    name = "differences" if form is nearest_by_differences else "BLAS"
    report("kmeans", ok,
           "%d points, %d dims, %d clusters, %d iteration%s (%s), "
           "%s, centroids max |err| %.2g, inertia %.6g -> %.6g%s; "
           "%s %.1f ms, NumPy %.1f ms (%s form, %d thread%s, chunks of %d; one assignment: "
           "differences %.1f ms, BLAS %.1f ms): %.1fx; "
           "an unchunked n x k distance matrix would take %.3g MB"
           % (n, dims, k, len(inertia), "s" if len(inertia) > 1 else "",
              "converged" if moved == 0 else "%d points moved in the last" % moved,
              "labels identical" if ties == 0 else "%d labels differ (ties)" % ties,
              error, inertia[0], inertia[-1], "" if decreasing else " (INERTIA INCREASED)",
              "python backend" if emulated else "GPU", gpu_seconds * 1e3,
              cpu_seconds * 1e3, name, threads, "s" if threads > 1 else "", args.chunk,
              measured[nearest_by_differences] * 1e3, measured[nearest_by_blas] * 1e3,
              cpu_seconds / gpu_seconds, n * k * 8 / 1e6))
    show_source(kmeans)


if __name__ == "__main__":
    main()
