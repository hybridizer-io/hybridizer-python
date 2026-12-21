---
id: backends
title: Backends & Precision
sidebar_label: Backends & Precision
sidebar_position: 4
description: Choosing the GPU backend in Hybridizer Python, Metal software double and single precision, and the python backend for debugging without a GPU.
keywords: [Hybridizer, Python, backend, CUDA, HIP, Metal, precision, float32, pdb, debugging]
---

# Backends & Precision

## Choosing the GPU

Nothing to do: the first call that needs a GPU picks the first usable of **CUDA, HIP and Metal**, in that order, and on that backend the GPU with the most memory (the next one is tried if a context cannot be created).

```python
import hybridizer
print(hybridizer.backends())   # each backend: usable or not, and why not
print(hybridizer.devices())    # every GPU the usable backends see, in the order tried
```

To choose, before anything else runs:

```python
hybridizer.init("hip", device=1)
```

or with environment variables, which also apply to the samples:

```bash
HYBRIDIZER_BACKEND=hip HYBRIDIZER_DEVICE=1 python my_script.py
```

`import hybridizer` and `processfunction` work on any machine, GPU or not: a backend's libraries are only looked for when it is first initialised. A kernel transcoded for one backend is transcoded again, automatically, when compiled or launched under another. To write for a backend other than the active one: `processfunction(f, target="metal")`.

What only CUDA has — the PTX itself, `initcuda`'s status code — is in `hybridizer.cuda`.

### Per-backend notes

| Backend | Notes |
|---|---|
| `cuda` | NVRTC compiles the kernel to PTX, the driver links it to a cubin. Needs a driver for CUDA 13 (R580+); NVRTC comes from the `nvidia-cuda-nvrtc` wheel |
| `hip` | HIPRTC compiles for the GPU's `--offload-arch` on [Windows](./getting-started#amd-on-windows) and Linux (ROCm 7). On Linux, device `print` needs PCIe atomics between host and GPU. A slot without them can cause `hipErrorIllegalState` at launch. |
| `metal` | The system Metal compiler, MSL 3.2. macOS 15, Apple7 GPU (M1 or later). Software `double` by default; no `print`, no recursion, no 64-bit atomics |
| `python` | Runs the kernel in the interpreter, one GPU thread at a time. Never chosen automatically |

## Metal and precision

### Software double by default

Apple GPUs have no FP64 unit. By default, a Python `float` is computed on Metal as `hyb_double`: IEEE-754 binary64 in 64-bit integer arithmetic, **bit for bit identical to Python's results**. The `math` functions use fdlibm (within 1 ulp, 2 for the hyperbolic functions) and CPython's own algorithms for `remainder`, `gamma` and `lgamma`.

Arithmetic-bound kernels run slower than on a GPU with a double unit; memory-bound ones barely notice.

### Opting into single precision

For a kernel that tolerates single-precision rounding, select native FP32 when transcoding it:

```python
hc = hybridizer.compile(
    hybridizer.processfunction(saxpy, target="metal", precision="single"))
x, y = x.astype(numpy.float32), y.astype(numpy.float32)
hybridizer.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, 2.0, x, y)
```

- It applies to float arguments, literals, intermediate results and the device functions the kernel calls: an accumulator starting at `0.0` rounds to FP32 after each addition.
- A single-precision kernel accepts `float32`, integer and boolean arrays. A `float64` array, an `NDArray[numpy.float64]` annotation or `float64` shared memory is refused by name: convert explicitly before launch.
- `math.erf`, `erfc`, `gamma` and `lgamma` still use software routines internally and return FP32.
- The fast-math setting is independent.

`precision` is accepted on every backend. `None` and `"double"` change nothing. Only Metal implements `"single"` so far: on CUDA, HIP and the python backend it emits `hybridizer.PrecisionWarning` (a `UserWarning`) and the kernel runs in double. To make it an error:

```python
import warnings
warnings.simplefilter("error", hybridizer.PrecisionWarning)
```

:::warning What single precision changes, silently
Measured on an Apple M5 Pro; each case is correct in double.

- **Integers through a float are exact only up to 2²⁴**: `int(n * 1.0)` with `n = 50000001` gives 50000000. This covers indices computed through a float.
- **A uniform draw can reach 1.0**: `4294967295 / 4294967296.0 < 1.0` is false, so `log(1 - u)` in a Monte Carlo kernel can be the log of zero.
- **Values beyond ~3.4e38 become infinity**: `x * 1e-10` with `x = 1e39` gives `inf`.
- **Subnormals (below ~1.2e-38) are flushed to zero** by subtraction and comparison: `1e-40 == 2e-40` is true.
- **`math.isclose`'s default tolerance** (1e-09) is below float32's resolution (~6e-8): ten additions of 0.1 give 1.0000001, which `isclose(s, 1.0)` rejects. A kernel cannot pass `rel_tol`: write `abs(a - b) <= 1e-6 * max(abs(a), abs(b))`.
:::

## The python backend: no GPU, and debugging

A fourth backend runs a kernel with no GPU at all:

```python
hybridizer.init("python")
```

or `HYBRIDIZER_BACKEND=python`. The kernel's own Python function is called once per GPU thread, in the interpreter, with thread indices, `syncthreads()`, `shared()` and `atomic_add()` behaving as on a device. It still transcodes each kernel (with the CUDA transcoder), so what it accepts is what a GPU would take.

It is **hundreds of times slower** than a GPU, and it checks the **algorithm and its threading, not the generated code**. Use it on machines without a GPU, in CI, and to step through a kernel with `pdb`.

### Debugging a kernel with pdb

A conditional breakpoint stops the GPU thread it names, with the other threads of its block parked:

```python
# debug_sum.py
import numpy
import hybridizer
from hybridizer import shared, syncthreads, threadIdx

def block_sum(a, out):
    buf = shared(numpy.float64, 8)
    i = threadIdx.x
    buf[i] = a[i]
    syncthreads()
    s = 4
    while s > 0:
        if i < s:
            buf[i] = buf[i] + buf[i + s]
        syncthreads()
        s = s // 2
    if i == 0:
        out[0] = buf[0]

hybridizer.init("python")
hc = hybridizer.compile(hybridizer.processfunction(block_sum))
out = numpy.zeros(1)
hybridizer.launch(hc, 1, 1, 1, 8, 1, 1, 0, 0, numpy.arange(8.0), out)
print(out[0])
```

```
$ python -m pdb debug_sum.py
(Pdb) b 13, threadIdx.x == 1
(Pdb) c
> debug_sum.py(13)block_sum()
-> buf[i] = buf[i] + buf[i + s]
(Pdb) p threadIdx.x, s, buf[i], buf[i + s]
(1, 4, np.float64(1.0), np.float64(5.0))
```

From Python 3.14, `python -m pdb` traces only the thread it starts on. For kernels with barriers, use pdb's settrace backend before the launch: `import pdb; pdb.Pdb(backend="settrace").set_trace()`.

### Settings: `hybridizer.python`

| Setting | Effect |
|---|---|
| `strict` (`HYBRIDIZER_PYTHON_STRICT`) | On by default: `processfunction` refuses what the transcoder refuses. Off, a refusal is a `TranscodeWarning` and the kernel runs on the python backend only |
| `order` | `"ascending"`, `"descending"` or `"random"` (with `seed`): the order threads run in — a race shows up as a different answer |
| `free_running` | Real concurrent threads |
| `only` | Run a subset of the threads, e.g. `only=[(0, 1)]` |
| `options()` | Set them for a `with` block |

```python
with hybridizer.python.options(order="descending"):
    hybridizer.launch(hc, ...)
```

### What it does not check

The python backend runs Python's semantics, where the device runs the transcoder's. Where they differ, it does what Python does:

- Integers are unbounded while computed (64-bit on the device; a stored cell wraps as on the device).
- A division by zero raises `ZeroDivisionError`.
- An out-of-range index raises and ends the thread (on the device, the access is skipped and the thread continues).
- Shared memory starts as zeros (uninitialised on a device).
- Device limits (grid sizes, shared memory size) and Metal's lack of 64-bit atomics are not checked; `print` and recursion are refused only with `target="metal"`.
- Threads run one after another to their next barrier, not in lock-step warps.
- An `Out` array's initial contents are visible to the kernel under `arrays="copy"`.

## Next Steps

- [Writing Kernels](./writing-kernels)
- [Troubleshooting](./troubleshooting)
- [Metal Backend for C#](/platforms/metal)
