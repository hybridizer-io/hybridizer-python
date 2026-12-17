# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Compare Metal arithmetic precision on the sample's clamped 3x3 box blur.

    PYTHONPATH=src python tests/gpu/metal_blur.py

Times synchronous launches after warmup. The resident run uses DeviceArray
inputs and outputs. The copy run includes launch's host/device array copies.
"""

from pathlib import Path
import statistics
import sys
import time

import hybridizer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "samples" / "2.Imaging"))
from box_blur import box_blur, reference


def main():
    hybridizer.init("metal")
    device = next(row[2] for row in hybridizer.devices() if row[5])
    width = height = 2048
    block = 16
    launch_args = (width // block, height // block, 1, block, block, 1, 0, 0,
                   width, height, 1)
    warmups, repeats = 3, 12
    pixels = np.random.default_rng(4).random((height, width), dtype=np.float32)
    ref64 = reference(pixels.astype(np.float64), 1)
    ref32 = reference(pixels, 1)
    double = hybridizer.compile(hybridizer.processfunction(box_blur.lowered, target="metal"))
    single = hybridizer.compile(
        hybridizer.processfunction(box_blur.lowered, target="metal", precision="single"))
    cases = [
        ("FP64 / float64", double, np.float64, ref64),
        ("FP64 / float32", double, np.float32, ref64.astype(np.float32)),
        ("FP32 / float32", single, np.float32, ref32),
    ]
    print(f"{device}, {width} x {height}, {block} x {block} threads per group; "
          f"{warmups} warmups, median of {repeats} synchronous launches")
    for mode in ("resident", "copy"):
        runs = []
        for label, kernel, dtype, expected in cases:
            src = pixels.astype(dtype, copy=False)
            dst = np.full_like(src, np.nan)
            if mode == "resident":
                src, dst = hybridizer.device_array(src), hybridizer.device_array(dst)
            runs.append((label, kernel, src, dst, expected, []))

        copies_before = hybridizer._hybridizer._transfer_info()
        for i in range(-warmups, repeats):
            # Each variant takes each position equally often during timing.
            first = i % len(runs)
            for _, kernel, src, dst, _, times in runs[first:] + runs[:first]:
                start = time.perf_counter_ns()
                hybridizer.launch(kernel, *launch_args, src, dst, arrays="copy")
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if i >= 0:
                    times.append(elapsed)
        if mode == "resident":
            assert hybridizer._hybridizer._transfer_info() == copies_before
        medians = []
        for label, _, _, dst, expected, times in runs:
            result = dst.to_host() if mode == "resident" else dst
            np.testing.assert_array_max_ulp(result, expected, maxulp=1)
            differing = np.count_nonzero(result != expected)
            err = np.max(np.abs(result.astype(np.float64) - ref64))
            median = statistics.median(times)
            medians.append(median)
            print(f"{mode:8} {label}: {median:.3f} ms, "
                  f"max abs error vs FP64 {err:.3g}, {differing} pixels differ from dtype reference")
        print(f"{mode:8} FP32 speedup {medians[0] / medians[2]:.2f}x; "
              f"at equal float32 storage {medians[1] / medians[2]:.2f}x")


if __name__ == "__main__":
    main()
