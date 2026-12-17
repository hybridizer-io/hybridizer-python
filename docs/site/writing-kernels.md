---
id: writing-kernels
title: Writing Python Kernels
sidebar_label: Writing Kernels
sidebar_position: 3
description: What a Hybridizer Python kernel can contain, type annotations, In/Out directions, device arrays, shared memory, atomics and errors.
keywords: [Hybridizer, Python, kernel, NDArray, annotations, shared memory, atomic_add, device_array]
---

# Writing Python Kernels

There are two ways to write one. With [`@parallel`](#parallel-loops) you write the loop and Hybridizer distributes its iterations. With an explicit kernel you write what one GPU thread does, and launch it with a grid you choose; the rest of this page, from [What a kernel can use](#what-a-kernel-can-use), applies to both.

An explicit kernel is an ordinary Python function that returns nothing and writes its results into arrays. It sees the names of the module it is defined in — its imports, functions and constants.

## Parallel loops

Save the program in a Python file so that Hybridizer can read its source.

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

`@parallel` distributes the outer `range(n)`. Iterations may run in any order, and you are responsible for their independence, including when two arrays share storage: `y[i] = y[i - 1] + x[i]` needs an ordered loop. The bound must be an integer parameter up to 2**31 - 1. The first non-empty call compiles the loop; later calls reuse it, even when `n` changes. `f.prepare()` compiles ahead of time (before timing), `f.source` shows the generated code, and `f.__wrapped__(...)` runs the original Python loop.

### Mixing Python and GPU work with `prange`

When the function must also allocate, reduce or return, mark each parallel loop with `hybridizer.prange`. The rest runs in Python, and each loop finishes before Python continues.

```python
import numpy
import hybridizer

@hybridizer.parallel
def normalize(x):
    weights = numpy.empty_like(x)
    for i in hybridizer.prange(len(x)):
        weights[i] = x[i] * x[i]
    total = float(weights.sum())
    if total > 0.0:
        for i in hybridizer.prange(len(x)):
            weights[i] = weights[i] / total
    return weights

x = numpy.random.rand(1000)
numpy.testing.assert_allclose(normalize(x), x**2 / numpy.sum(x**2))
```

`prange` takes the arguments of `range`, including a start and a negative step; outside `@parallel` it is a normal Python range. An enclosing `range` runs in Python and reaches the parallel loop once per iteration; a `range` inside the marked loop runs in order on the device. Each iteration has its own local variables, so pass results to the next loop in an array.

### Two and three dimensions

Two or three directly nested `prange` loops run in one launch, the innermost on x. Each inner `prange` is the only statement of its parent loop.

```python
import numpy
import hybridizer
from hybridizer import prange

@hybridizer.parallel
def transpose(src):
    rows, cols = src.shape
    dst = numpy.empty((cols, rows), dtype=src.dtype)
    for row in prange(rows):
        for col in prange(cols):
            dst[col, row] = src[row, col]
    return dst

image = numpy.arange(35.0).reshape(5, 7)
numpy.testing.assert_array_equal(transpose(image), image.T)
```

The bounds of an inner loop may depend on the outer indices, as in `prange(i + 1)`, to visit a triangle. They must be affine in those indices (`i * j` is refused), and the step must not depend on them. With two loops and an inner step of 1 or -1, one thread runs for each point of the triangle; other dependent domains run on an enclosing rectangle whose extra positions are skipped.

```python
import numpy
import hybridizer
from hybridizer import prange

@hybridizer.parallel
def distances(x):
    n = len(x)
    result = numpy.zeros((n, n))
    for i in prange(n):
        for j in prange(i):
            distance = abs(x[i] - x[j])
            result[i, j] = distance
            result[j, i] = distance
    return result

points = numpy.array([1.0, 7.0, 3.0])
numpy.testing.assert_array_equal(distances(points), numpy.abs(points[:, None] - points))
```

For a function that is only two nested `range` loops, `@parallel(collapse=2)` distributes both.

### Options

- `threads` sets the block size per axis (128 in 1D, 16 per axis in 2D, 8 in 3D; at most 1024 threads per block) and `blocks` caps the blocks per axis (256 by default); larger ranges are covered by repeated strides.
- `f.with_options(arrays="copy")(...)` copies the arrays to the GPU and back instead of mapping them; see [Moving data](#moving-data-mapped-copied-or-resident). `In` and `Out` annotations apply, and device arrays stay on the GPU in either mode. Both calls reuse the same compiled kernel.

### Restrictions

- A parallel loop cannot use `break`, `continue`, `return` or `for ... else`; a `range` loop inside it can use `break` and `continue`.
- Keep the indices and bounds of a parallel loop unchanged inside it, and keep scalar assignments local to each iteration. Use arrays for what Python needs after the loop.
- Import `prange` at module scope. A start or step must fit in a signed 32-bit integer, and each axis holds up to 2**31 - 1 iterations; an empty range compiles and runs nothing, though the surrounding Python still runs.
- The signature is fixed at the first call; defaults and keyword arguments work. Values from the enclosing scope are not seen: pass them as parameters.

## What a kernel can use

| Category | Supported |
|---|---|
| **Thread coordinates** | `threadIdx`, `blockIdx`, `blockDim`, `gridDim` (`.x`, `.y`, `.z`), imported from `hybridizer` |
| **numpy arrays** | `float64`, `float32`, `int64`, `int32`, `int16`, `int8`, `uint32`, `uint8`, `bool`; any number of axes (`a[i, j]`); non-contiguous views (`a[::2]`, `a.T`, `a[:, j]`, `a[::-1]`); `len(a)`; slicing inside the kernel (`v = a[2:10]`) |
| **Scalars** | `int`, `float`, `bool`, `complex`, numpy scalars as arguments |
| **Arithmetic & control flow** | `+ - * / // % **`, bitwise operators, comparisons (chained too), `and`/`or`/`not`, `x if c else y`, `if`/`elif`/`else`, `while`, `for ... in range(...)`, `break`, `continue`, tuple unpacking, local lists and tuples |
| **Builtins** | `min`, `max`, `abs`, `len`, `int()`, `float()`, `bool()`, `complex` |
| **`math` module** | `sqrt`, `exp`, `log`, trigonometric and hyperbolic functions, `erf`, `gamma`, `floor`, `ceil`, `fmod`, `pi`, `e`… also through `from math import ...` |
| **Your functions** | Called from the kernel, they become device functions: they may return values, take default and keyword arguments, live in another module, and recurse (not on Metal). Lambdas inside the kernel work too |
| **Module-level constants** | `TILE = 16` — folded in at transcode time |
| **Shared memory** | `buf = shared(numpy.float64, 256)`, `syncthreads()` |
| **Atomics** | `atomic_add(a, i, v)` on every integer and float dtype (not 64-bit on Metal) |
| **Errors** | `assert` and `raise` reach Python from `launch` |

**Not supported on the device:** `dict`, strings and f-strings, `try`/`except`, `with`, `global`, `del`, user classes, and Python objects passed in other than numbers, numpy arrays, lists and tuples. On Metal, `print` and recursion are refused too. When something is not supported, `processfunction` raises an error that names the construct.

## Annotate what you compute with

Without annotations a kernel still runs, but every value whose type is unknown is a tagged cell, and each operation on it tests the tag on the GPU.

**Scalars.** Unannotated, a scalar is a boxed Python value: comparisons and `+ - *` work on it, but `//` does not compile. Annotate the ones you compute with:

```python
def scale(n: int, factor: float, out):
    ...
```

`n: int` becomes an `int` on the GPU, `factor: float` a `double`.

**Arrays.** Unannotated, every `a[i]` asks the array for its dtype and returns a boxed value. `NDArray` from `numpy.typing` makes the read a load and the arithmetic the machine's:

```python
import numpy
from numpy.typing import NDArray

def blur(w: int, h: int, src: NDArray[numpy.float32], dst: NDArray[numpy.float32]):
    ...
```

The element type is numpy's own name (`float64`, `float32`, `int64`, `int32`, `int16`, `int8`, `uint64`, `uint32`, `uint16`, `uint8`, `bool_`), and `launch` refuses an array of any other dtype by name. On an RTX 3060 Ti, annotating the arrays takes a 1000×1000 matrix product from 29 ms to 17 ms and a radius-12 box blur from 28 ms to 18 ms — within a few percent of hand-written CUDA.

**Array indices must be integers**, as in numpy: `a[i / 2]` is refused at transcode time; write `a[i // 2]` or `a[int(x)]`.

## Moving data: mapped, copied, or resident

The examples below call `launch`. For `@parallel`, `arrays="copy"` is `f.with_options(arrays="copy")(...)`, and device arrays are passed in place of numpy arrays.

### Mapped (the default)

numpy arrays are mapped into the GPU's address space for the launch: nothing is copied, and results are in the arrays when `launch` returns. Under CUDA and HIP, a mapped array is host memory read across the bus.

### Copied

```python
hybridizer.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, x, y, arrays="copy")
```

copies the arrays to the GPU and back. Faster for a kernel that reads at random or returns to the same cells from far away (a column of a large matrix, a gather, a lookup table).

### `In` and `Out`

With `arrays="copy"`, directions save the copy a parameter does not need, as C#'s `[In]` and `[Out]`:

```python
from hybridizer import In, Out

def saxpy(n: int, a: float, x: In[NDArray[numpy.float64]], y: Out[NDArray[numpy.float64]]):
    ...
```

- An `In` array is copied to the GPU and not back. A store into an `In` parameter is refused at compile time.
- An `Out` array is not copied to the GPU, only back: a cell the kernel does not write comes back as whatever the GPU memory held.
- A bare `In` / `Out` works for an untyped array or a list. `Out[int]` is refused.
- In the default mapped mode, directions change nothing.

### Device arrays

An array used launch after launch can stay on the GPU:

```python
d = hybridizer.device_array(x)     # copies x's cells once
for _ in range(100):
    hybridizer.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, d)   # nothing moved
result = d.to_host()               # a new numpy array
d.copy_from(x2)                    # overwrite from an array of the same shape and dtype
d.free()                           # or drop the last reference
```

For an array the kernel writes before anything reads it, `device_empty` allocates GPU memory without copying anything into it, as `numpy.empty` does on the host:

```python
d = hybridizer.device_empty((paths, days), numpy.float32)   # dtype defaults to float
```

`d` has `shape`, `dtype`, `ndim`, `nbytes`, `backend` and `device`. A `device_array` is a snapshot: `x` and `d` are independent from then on. It is only usable under the backend and on the device that made it — and on CUDA only until the next `init()`.

### Which to choose

Whole launches, transfers included, RTX 3060 Ti, CUDA 13.0:

| Kernel | `map` | `copy` | `copy`, `In` inputs |
|---|---|---|---|
| Vector add, 16 M doubles | 39 ms | 74 ms | 52 ms |
| Box blur, 1920×1080, radius 3 | 5.6 ms | 8.7 ms | 7.0 ms |
| Matrix product, 1000×1000, no tiling | 69 ms | 26 ms | 24 ms |
| Eight random gathers per element, 4 M | 281 ms | 70 ms | 44 ms |

- **Map** when the kernel streams through its arrays or stays near where it last read (stencils, tiles loaded into shared memory).
- **Copy** for random or far-apart reads.
- **Device arrays** for data reused across launches.
- On Apple Silicon memory is unified: both modes cost about the same.

## Shared memory and barriers

```python
from hybridizer import shared, syncthreads, threadIdx, blockIdx, blockDim

def block_sum(n: int, a: NDArray[numpy.float64], partial: NDArray[numpy.float64]):
    buf = shared(numpy.float64, 256)
    t = threadIdx.x
    i = blockIdx.x * blockDim.x + t
    buf[t] = a[i] if i < n else 0.0
    syncthreads()
    s = blockDim.x // 2
    while s > 0:
        if t < s:
            buf[t] = buf[t] + buf[t + s]
        syncthreads()
        s = s // 2
    if t == 0:
        partial[blockIdx.x] = buf[0]
```

- **Shared memory sizes are literals** (`shared(numpy.float64, 256)`, not `n`): the GPU needs them at compile time. Launch with a matching block size.
- **`syncthreads()` must be reached by every thread** of the block: keep it outside any `if` that depends on the thread index.

## Atomics

`atomic_add(a, i, v)` adds `v` to `a[i]` indivisibly and returns the previous value, on every integer and float dtype. On Metal, a 64-bit cell (`float64`, `int64`) is refused with a `TypeError`: use `float32` or `int32`.

## Errors on the device

- **`raise` and `assert`**: `launch` raises the exception the kernel named (builtin types; your own classes arrive as `RuntimeError` with their name), with the message and the line. The thread that raised stops; the others finish, so arrays may hold partial results. The GPU stays usable.
- **Indices**: a negative index counts from the end; an index outside its axis is skipped (nothing written, a read gives zero) and `launch` raises `IndexError`, naming the axis and the kernel. The check costs about 2 % on a stencil; `hybridizer.compile(hc, boundscheck=False)` removes it once the indices are known good.
- **Typed arrays**: `launch` refuses an array whose dtype does not match its annotation, by name.
- **Traps**: an operation on a value of the wrong type, a float used as an index when its type was only known at run time… Under CUDA and HIP the kernel stops with `CUDA_ERROR_LAUNCH_FAILED` (or HIP's), and **the context does not survive: restart Python**. Metal has no trap: `launch` raises `RuntimeError` and the device stays usable.

## Costs to keep in mind

Fixed cost of a launch (one block of 32 threads, averaged over 2,000 launches):

| | No array | One array, mapped | One array, copied |
|---|---|---|---|
| CUDA 13.0, RTX 3060 Ti, Linux | 32 µs | 350 µs | 185 µs |
| HIP, ROCm 7.2, RX 9060 XT, Linux | 100 µs | 263 µs | 380 µs |
| Metal, M5 Pro, macOS | 148 µs | 153 µs | 145 µs |

Transcoding and compiling a small kernel takes 0.05 to 0.3 s, once; the loaded module is cached in the kernel dict. Marshalling dominates short kernels: a vector add can be slower than numpy on the CPU. Hybridizer pays off when the kernel does real work per element.

## Gotchas

- **Import what a kernel uses at the top of its module.** A kernel does not see the local variables of an enclosing function; an `import` inside a function is one of those, and the kernel is refused with `'threadIdx' is not a name this kernel can see`.
- **Module-level numbers are folded in at transcode time**: rebinding one after `processfunction` does not change the compiled kernel.
- **One thread at a time**: a backend's context belongs to the thread that called `init`, and `launch` holds the GIL until the kernel is done.
- **Passing a lambda or a function as a launch argument** is not available; lambdas written inside the kernel are.

## Next Steps

- [Backends & Precision](./backends)
- [Troubleshooting](./troubleshooting)
- [Known Limitations](./limitations)
