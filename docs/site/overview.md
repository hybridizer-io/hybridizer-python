---
id: overview
title: Hybridizer Python
sidebar_label: Overview
sidebar_position: 1
description: Run ordinary Python functions as GPU kernels on NVIDIA (CUDA), AMD (HIP) and Apple (Metal) GPUs, on numpy arrays.
keywords: [Hybridizer, Python, GPU, numpy, CUDA, HIP, Metal, kernel, pip]
---

# Hybridizer Python

**Hybridizer Python** runs ordinary Python functions on a GPU. Mark a loop whose iterations are independent with `@hybridizer.parallel`; the package transcodes it to the GPU's language, compiles it at run time for the GPU in the machine, and runs it on numpy arrays.

Save this example in a Python file, so that Hybridizer can read its source.

```python
import numpy
import hybridizer

@hybridizer.parallel
def saxpy(n: int, a: float, x, y):
    for i in range(n):
        y[i] = a * x[i] + y[i]

n = 1 << 20
x, y = numpy.random.rand(n), numpy.random.rand(n)
expected = 2.0 * x + y
saxpy(n, 2.0, x, y)
numpy.testing.assert_allclose(y, expected)
```

`@parallel` distributes the outer `range(n)` across the GPU. The first call compiles the loop and later calls reuse it. When you need the GPU's own model — thread and block indices, shared memory, atomics — write the kernel yourself and launch it with `processfunction`, `compile` and `launch` (see [Getting Started](./getting-started#explicit-kernels-and-launch)).

```bash
pip install hybridizer-python
```

The package is published on PyPI as **`hybridizer-python`** (the name `hybridizer` belongs to an unrelated project) and is imported as `hybridizer`. Source, samples and notebooks: [github.com/hybridizer-io/hybridizer-python](https://github.com/hybridizer-io/hybridizer-python) (MIT license).

## Backends

One wheel serves every backend: it loads the GPU's runtime the first time it needs one.

| Backend | GPU | OS | Compiler (at run time) | You install |
|---|---|---|---|---|
| `cuda` | NVIDIA, compute capability 7.5+ | Linux x86_64, Windows x64 | NVRTC (from pip) | The NVIDIA driver (R580+) |
| `hip` | AMD | Linux x86_64, Windows x64 | HIPRTC | ROCm 7 on Linux, [AMD driver and HIPRTC](./getting-started#amd-on-windows) on Windows |
| `metal` | Apple Silicon, M1 or later | macOS 15+ | The system Metal compiler | Nothing |
| `python` | None: runs in the interpreter | Anywhere | None | Nothing |

The backend is chosen for you: the first usable of CUDA, HIP and Metal, and on it the GPU with the most memory. The `python` backend is never chosen automatically; it runs a kernel one GPU thread at a time in the interpreter, for machines without a GPU and for debugging with `pdb`. See [Backends & Precision](./backends).

**No GPU toolkit and no C++ compiler are needed**: wheels are prebuilt for Windows x64, Linux x86_64 and macOS 15 arm64, for CPython 3.9 to 3.15.

## How it works

`@parallel` builds an ordinary kernel (a grid-stride loop over your `range`, or over each `prange`) and runs the three steps below for you. Each parallel loop finishes before Python continues.

```
 Python function
      |  processfunction      source -> ast -> typed expressions
      v                       -> source in the target's dialect (CUDA, HIP or Metal)
 hc["source"]
      |  compile              NVRTC -> PTX -> cubin  |  hiprtc -> code object  |  Metal
      v
 hc["binary"]
      |  launch               load the module (cached), marshal the arguments,
      v                       run, read errors back
 results in the numpy arrays
```

Each step takes the kernel — a plain Python `dict` — and returns it with more in it (`source`, `intermediate`, `binary`…). `print(hc["source"])` shows the generated code.

Python is dynamically typed; a GPU kernel is not. Hybridizer does two things:

1. **It carries Python's dynamic typing onto the device.** A value whose type is unknown at compile time is a tagged cell; arithmetic and indexing on it dispatch at run time, on the GPU, as the interpreter would.
2. **It uses a static type wherever one is known.** An annotation (`n: int`, `a: float`, `x: NDArray[numpy.float32]`), a literal, a thread index or an operation on typed operands is a plain `int`, `int64_t`, `double` or `bool` — as fast as hand-written GPU code.

So a kernel is as fast as its annotations allow, and a kernel with none still runs. See [Writing Kernels](./writing-kernels).

## Python semantics, on the GPU

- **Indices are Python's**: `a[-1]` is the last element; an out-of-range index raises `IndexError` from `launch`, naming the axis and the kernel.
- **`raise` and `assert` reach Python**: `launch` raises the exception the kernel named, with its message and line, and the GPU stays usable.
- **Integers are 64 bits** wide; `math` functions map to the GPU's.
- **What cannot be translated is refused at transcode time**, with an error that names the construct, rather than crashing on the GPU.

## Python and C#

Hybridizer Python shares the concepts of the C# toolchain — CUDA-style thread indexing, grid-stride loops, shared memory, `In`/`Out` directions — but not its pipeline: it transcodes Python source at run time, where the C# toolchain transcodes MSIL at build time.

| | C# | Python |
|---|---|---|
| Input | MSIL (.NET assemblies) | Python source |
| When | Build time | Run time (cached per kernel) |
| GPU backends | CUDA; HIP and Metal in early access | CUDA, HIP, Metal |
| CPU backends | OMP, AVX, AVX512, NEON | `python` (interpreter, for checking and debugging) |
| Distribution | NuGet + `hybridizer` dotnet tool | `pip install hybridizer-python` |

## Next Steps

- [Getting Started](./getting-started) — Install, check the machine, run the samples
- [Writing Kernels](./writing-kernels) — What a kernel can contain, annotations, memory
- [Backends & Precision](./backends) — Choosing the GPU, Metal single precision, the python backend
- [Troubleshooting](./troubleshooting)
- [Known Limitations](./limitations)
