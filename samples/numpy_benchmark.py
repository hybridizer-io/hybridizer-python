# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Timing and exact checks shared by inventory, backtest and viewshed."""

import argparse
import statistics
import time
from functools import partial

import numpy

from common import CpuPool, cpu_count, init, report, shared_memory_fits

import hybridizer


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", action="store_true", help="print the generated kernel")
    parser.add_argument("--benchmark", action="store_true",
                        help="compare NumPy worker counts and three GPU memory modes")
    parser.add_argument("--cpu-workers", type=int,
                        help="benchmark this process count alongside serial NumPy")
    args = parser.parse_args()
    if args.cpu_workers is not None:
        if not 1 <= args.cpu_workers <= cpu_count():
            parser.error(f"--cpu-workers must be between 1 and {cpu_count()}")
        args.benchmark = True
    return args


def median_ms(call, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


def measure_cpu(call):
    for _ in range(3):
        call()
    return statistics.median(median_ms(call, 7) for _ in range(3))


def compare(args, kernel, bounds, inputs, output, reference, *, triangle=False):
    """Check a 2D integer result against NumPy, optionally timing each memory mode.

    The kernel takes scalar bounds, input arrays and a single output array.
    The NumPy function fills a slice of rows so CpuPool can split the work.
    """
    backend = init()
    rows = len(output)
    valid = numpy.tril_indices(rows, -1) if triangle else numpy.s_[:]
    expected = numpy.empty_like(output)

    def serial():
        reference([*inputs, expected], slice(0, rows))

    def check(label, actual):
        wrong = numpy.count_nonzero(actual[valid] != expected[valid])
        if wrong:
            report(kernel.__name__, False, f"{label} differs from NumPy in {wrong} cells")

    def mapped():
        kernel(*bounds, *inputs, output)

    serial()
    kernel.prepare()
    output.fill(numpy.iinfo(output.dtype).min)
    mapped()
    check(backend, output)
    if backend == "python":
        return "python backend, exact match with NumPy"
    if not args.benchmark:
        cpu = median_ms(serial, 3)
        gpu = median_ms(mapped, 3)
        check(backend, output)
        return (f"NumPy (1 process) {cpu:.2f} ms, {backend.upper()} mapped {gpu:.3f} ms "
                f"({cpu / gpu:.1f}x)")

    # Exclude pool startup and initial data preparation. Dispatching the jobs
    # and waiting for their results are part of each measured call.
    best = (measure_cpu(serial), 1)
    cores = cpu_count()
    counts = [args.cpu_workers] if args.cpu_workers else [cores * i // 4 for i in range(1, 5)]
    arrays = [*inputs, output]
    if not shared_memory_fits(sum(a.nbytes for a in arrays)):
        counts = []
    for workers in sorted(set(counts)):
        if workers <= 1:
            continue
        with CpuPool(workers, *((a.shape, a.dtype) for a in arrays)) as pool:
            for i, source in enumerate(inputs):
                pool.arrays[i][:] = source
            pool.arrays[-1].fill(numpy.iinfo(output.dtype).min)
            # Later rows of a triangle have more work. Give each worker
            # several pieces so that short rows can share a worker.
            parts = workers * 4 if triangle else workers
            chunk = (rows + parts - 1) // parts
            elapsed = measure_cpu(partial(pool.map, reference, rows, chunk))
            check(f"NumPy ({workers} processes)", pool.arrays[-1])
            best = min(best, (elapsed, workers))

    copied = kernel.with_options(arrays="copy")
    copy_out = numpy.full_like(output, numpy.iinfo(output.dtype).min)
    device_inputs = [hybridizer.device_array(a) for a in inputs]
    device_out = hybridizer.device_array(copy_out)
    calls = [("map", mapped),
             ("copy", lambda: copied(*bounds, *inputs, copy_out)),
             ("resident", lambda: kernel(*bounds, *device_inputs, device_out))]
    timings = {name: [] for name, _ in calls}
    for _, call in calls:
        for _ in range(5):
            call()
    # Rotate the starting mode. Only the resident case excludes transfers.
    for i in range(3):
        for name, call in calls[i:] + calls[:i]:
            timings[name].append(median_ms(call, 7))
        check("map", output)
        check("copy", copy_out)
        check("resident", device_out.to_host())

    cpu, workers = best
    modes = []
    for name, trials in timings.items():
        ms = statistics.median(trials)
        modes.append(f"{name} {ms:.3f} ms ({cpu / ms:.1f}x)")
    label = "1 process" if workers == 1 else f"{workers} processes"
    return f"NumPy ({label}) {cpu:.3f} ms, {backend.upper()} " + ", ".join(modes)
