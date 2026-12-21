---
id: limitations
title: Known Limitations of Hybridizer Python
sidebar_label: Known Limitations
sidebar_position: 6
description: What Hybridizer Python does not support today, in the language, the runtime, each backend and each platform.
keywords: [Hybridizer, Python, limitations, CUDA, HIP, Metal, python backend]
---

# Known Limitations

What is known **not** to work today. See [Writing Kernels](./writing-kernels) for what a kernel can contain.

## Language

- **`@parallel` runs independent iterations.** It does not check independence, including between arrays that share storage. It refuses `break`, `continue`, `return` and `for ... else` in a parallel loop, loop bounds that are not integers within 2**31 - 1, and products of two indices in the bounds of a nested `prange`.

- **An explicit kernel returns nothing.** It writes into its arrays; the functions it calls may return values.
- **No Python objects on the device** beyond numbers, numpy arrays, lists and tuples: no `dict`, no strings or f-strings, no user classes.
- **No exceptions inside a kernel**: `try`/`except` is refused; `raise` is a report to the caller, not control flow. The other threads finish, so arrays may hold partial results.
- **Not supported**: `with`, `global`, `del`.
- **Array indices must be integers**; shared memory sizes must be literals.
- **Unannotated scalars** do not support `//`; annotate them (`n: int`).
- **Module-level numbers are folded in at transcode time**: rebinding one after `processfunction` has no effect.
- **A kernel only sees its module's names**, not the locals of an enclosing function (including imports made inside a function).
- **Passing a lambda or a function as a launch argument** is not available; lambdas written inside the kernel are.
- **Array dtypes** are limited to `float64`, `float32`, `int64`, `int32`, `int16`, `int8`, `uint32`, `uint8` and `bool` (plus `uint64`/`uint16` through annotations); `launch` refuses an empty axis, another dtype or a non-native byte order, by name.

## Runtime

- **One thread at a time.** A backend's context belongs to the thread that called `init`; `launch` holds the GIL until the kernel is done.
- **Traps on CUDA and HIP are fatal to the context**: after `CUDA_ERROR_LAUNCH_FAILED` / `hipErrorLaunchFailure`, restart Python. (Metal reports a `RuntimeError` and stays usable.)
- **Device arrays** are only usable under the backend and device that made them, and on CUDA only until the next `init()`. A device array that is a view of a host array (`arrays="map"`) is not available yet.
- **Launch overhead** is 30 µs to 350 µs: short kernels such as a vector add can be slower than numpy on the CPU.

## Per backend

| Backend | Limitations |
|---|---|
| CUDA | Needs a driver for CUDA 13 (R580+) and a GPU of compute capability 7.5 or newer. Linux x86_64 and Windows x64 only |
| HIP | Linux with ROCm 7 or [Windows x64 with the AMD driver and HIPRTC](./getting-started#amd-on-windows). On Linux, device `print` needs PCIe atomics between host and GPU. |
| Metal | macOS 15 and an Apple7 GPU (M1 or later). No `print`, no recursion, no atomic add on 64-bit cells. Software double by default (exact, slower) |
| `precision="single"` | Implemented on Metal only; elsewhere a `PrecisionWarning` and double precision. Silently changes integer-through-float, uniform-draw, overflow, subnormal and `isclose` behavior (see [Backends & Precision](./backends#opting-into-single-precision)) |
| `python` | Hundreds of times slower than a GPU; runs Python's semantics rather than the generated code's, and does not check device limits |

## Platforms

Wheels exist for Windows x64, Linux x86_64 (glibc 2.28+) and macOS 15 arm64, for CPython 3.9 to 3.15. Elsewhere — Linux on ARM, musl, 32-bit, Intel Macs — pip builds from source, and only the `python` backend (or a GPU backend the platform has) can run kernels.
