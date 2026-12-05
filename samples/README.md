# Hybridizer Python samples

Write a GPU kernel as an ordinary Python function, and run it on an NVIDIA or an AMD GPU.

[hybridizer](https://pypi.org/project/hybridizer/), the Python side of
[Hybridizer](https://docs.hybridizer.io/), transcodes the function to CUDA,
compiles it at run time for the GPU in your machine, and launches it on numpy
arrays. These samples show how, from a vector add to a tiled matrix multiply.
Each one checks its own result against numpy on the CPU, so a sample that says
`ok` has been verified on your machine, not just run.

```python
def vector_add(n: int, a, b, c):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        c[i] = a[i] + b[i]
        i += blockDim.x * gridDim.x
```

## Quick start

You need an NVIDIA GPU with its driver installed, or an AMD GPU with the ROCm 7
runtime on Linux, and Python 3.9 or newer. No CUDA toolkit, no C++ compiler.
`doctor.py` checks the NVIDIA case; on AMD, `python -c "import hybridizer;
print(hybridizer.backends())"` says what was found.

**Linux**

```bash
git clone https://github.com/hybridizer-io/hybridizer-python-gpu.git
cd hybridizer-python-gpu/samples
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python doctor.py
python run_all.py
```

**Windows** (PowerShell)

```powershell
git clone https://github.com/hybridizer-io/hybridizer-python-gpu.git
cd hybridizer-python-gpu\samples
py -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python doctor.py
python run_all.py
```

`doctor.py` checks the machine step by step and says what to fix if
something is missing. `run_all.py` runs every sample and ends with
`7 of 7 samples passed` (on Metal, `6 of 6 samples passed, 1 skipped on
this backend`: Apple GPUs have no 64-bit atomics, which the histogram needs).

## Requirements

| | |
|---|---|
| GPU | An NVIDIA GPU of compute capability 7.5 or newer: Turing, Ampere, Ada, Hopper, Blackwell (GeForce RTX 20xx and later, T4, A100, L4, H100...). Or an AMD GPU that ROCm 7 supports, on Linux (tested on a Radeon RX 9060 XT, gfx1200) |
| Driver | NVIDIA driver **R580 or newer**, the one that supports CUDA 13.0 (`nvidia-smi` prints its version). On AMD, the ROCm 7 runtime, in `ROCM_PATH` or `/opt/rocm` |
| OS | Windows 10/11 x64, or Linux x86_64 with glibc 2.28 or newer (Ubuntu 20.04+, Debian 11+, RHEL/Rocky 8+). WSL2 works |
| Python | CPython 3.9 to 3.14, 64-bit |

What you do **not** need:

- **A CUDA toolkit.** NVRTC, the CUDA compiler hybridizer uses at run time,
  comes from the `nvidia-cuda-nvrtc` package that pip installs along with
  hybridizer. If a CUDA 13 toolkit is installed, it is used as a fallback.
- **A C++ compiler or Visual Studio.** The wheels on PyPI are prebuilt.

### Getting the driver

- **Windows, or a Linux desktop:** download it from
  [nvidia.com/drivers](https://www.nvidia.com/Download/index.aspx), or use your
  distribution's package (`sudo ubuntu-drivers install` on Ubuntu).
- **WSL2:** install the normal Windows driver, on the Windows side. Do not
  install a Linux driver inside WSL; `nvidia-smi` works in WSL as soon as the
  Windows driver is there.
- **Docker:** install the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  on the host and run the container with `--gpus all`.
- **Cloud:** any NVIDIA GPU instance with a current driver image.

## Installing hybridizer

`requirements.txt` pins the hybridizer release these samples were published
with:

```bash
pip install -r requirements.txt
```

That installs `hybridizer`, `numpy` and `nvidia-cuda-nvrtc`. To use hybridizer
in a project of your own:

```bash
pip install hybridizer-python numpy
```

Wheels are published for Windows x64 and Linux x86_64. Anywhere else pip falls
back to building from source, which needs a CUDA 13 toolkit (with `CUDA_PATH`
set) and a C++ compiler.

## The samples

| Sample | What it shows |
|---|---|
| [`1.Simple/vector_add.py`](1.Simple/vector_add.py) | The grid-stride loop every other sample uses |
| [`1.Simple/reduction.py`](1.Simple/reduction.py) | Sum of 10 M values: shared memory, `syncthreads()`, one partial sum per block |
| [`1.Simple/histogram.py`](1.Simple/histogram.py) | 10 M values into 256 bins, and a total that finishes on the device: `atomic_add()` |
| [`2.Imaging/mandelbrot.py`](2.Imaging/mandelbrot.py) | 2D grid, a device function, `complex` on the device; writes `mandelbrot.pgm` |
| [`2.Imaging/box_blur.py`](2.Imaging/box_blur.py) | A stencil over a 2D array, `range()` with negative bounds, `min`/`max` clamping |
| [`3.Maths/matrix_multiply.py`](3.Maths/matrix_multiply.py) | Tiled matrix product in shared memory, an `n: int` parameter, arrays annotated `NDArray[numpy.float64]` |
| [`4.Finance/black_scholes.py`](4.Finance/black_scholes.py) | `math.log/sqrt/exp/erf` on the device, `r: float` parameters, typed arrays, put-call parity check |

Run one, from any directory:

```bash
python 1.Simple/vector_add.py
```

```
vector_add               ok      1048576 elements in 8.1 ms (incl. transfers)
```

Add `--cuda` to also print the CUDA source hybridizer generated from the
Python function:

```bash
python 1.Simple/vector_add.py --cuda
```

Or run them all. Each sample runs in its own process, and the exit code is the
number of failures:

```bash
python run_all.py
```

```
1.Simple/histogram.py            histogram                ok      10000000 values, 256 bins, 10000000 of 10000000 increments kept, ...
1.Simple/reduction.py            reduction                ok      sum of 10000000 = 4999739.641473 (numpy 4999739.641473) in 20.5 ms
1.Simple/vector_add.py           vector_add               ok      1048576 elements in 8.1 ms (incl. transfers)
2.Imaging/box_blur.py            box_blur                 ok      1920x1080, radius 3, max |err| 0, 11.3 ms
2.Imaging/mandelbrot.py          mandelbrot               ok      1024x768, 0 pixels differ from numpy, 7.6 ms -> mandelbrot.pgm
3.Maths/matrix_multiply.py       matrix_multiply          ok      1000x1000, max |err| 1.1e-12, 58.4 ms (34 GFLOP/s fp64 incl. transfers)
4.Finance/black_scholes.py       black_scholes            ok      262144 options, max |err| 7.1e-14, put-call parity 5.7e-14, 6.6 ms

7 of 7 samples passed
```

Those timings are from an RTX 4070 Laptop GPU and include copying the arrays
to the GPU and back.

## Writing your own kernel

A complete program; save it anywhere and run it:

```python
import numpy
import hybridizer
from hybridizer import blockDim, blockIdx, gridDim, threadIdx


def saxpy(n: int, a: float, x, y):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        y[i] = a * x[i] + y[i]
        i += blockDim.x * gridDim.x


hybridizer.init()                                  # optional: chooses the GPU once per process
hc = hybridizer.processfunction(saxpy)             # Python -> source for this GPU
hc = hybridizer.compile(hc)                        # -> a module for this GPU

n = 1 << 20
x, y = numpy.random.rand(n), numpy.random.rand(n)
expected = 2.0 * x + y
hybridizer.launch(hc,
                  128, 1, 1,      # grid:  blocks in x, y, z
                  256, 1, 1,      # block: threads in x, y, z
                  0, 0,           # dynamic shared memory in bytes, stream
                  n, 2.0, x, y)   # the kernel's arguments, in order
assert numpy.allclose(y, expected)
print("saxpy ok")
```

numpy arrays are mapped into the GPU's address space for the launch, so the
result is simply in `y` when `launch` returns. Passing `arrays="copy"` to
`launch` copies them to the GPU and back instead, which is faster for a kernel
that reads its arrays at random or returns to the same cells from far away.
`print(hc["source"])` after `processfunction` shows the CUDA that was generated.

The samples wrap those calls in a small helper, `Kernel`, in
[`common.py`](common.py), which you are welcome to copy:

```python
k = Kernel(saxpy)                             # compiled once
seconds = k.launch(grid=(128, 1), block=(256, 1), args=(n, 2.0, x, y))
```

### What a kernel can use

- **Thread coordinates**: `threadIdx`, `blockIdx`, `blockDim`, `gridDim`
  (`.x`, `.y`, `.z`), imported from `hybridizer`.
- **numpy arrays** of `float64`, `float32`, `int64`, `int32`, `int16`, `int8`,
  `uint32`, `uint8` and `bool`, with any number of axes (`a[i, j]`), and views
  that are not contiguous: `a[::2]`, `a.T`, `a[:, j]`, `a[::-1]`. `len(a)`
  works, and so does slicing inside the kernel (`v = a[2:10]`).
- **Scalars.** Annotate the ones you compute with: `n: int` becomes a C++
  `int`, `r: float` a `double`. See the note below.
- **Typed arrays.** `a: NDArray[numpy.float64]` (from `numpy.typing`) tells
  the kernel what the array holds. Optional, and worth it in a kernel that
  spends its time computing: see the note below.
- **Python arithmetic and control flow**: `+ - * / // % **`, bitwise
  operators, comparisons (chained ones too), `and`/`or`/`not`,
  `x if c else y`, `if`/`elif`/`else`, `while`, `for ... in range(...)`,
  `break`, `continue`, tuple unpacking (`a, b = b, a`), local lists and tuples,
  `min`, `max`, `abs`, `len`, `int()`, `float()`, `bool()`, `complex`.
- **The math module**: `sqrt`, `exp`, `log`, the trigonometric and hyperbolic
  functions, `erf`, `gamma`, `floor`, `ceil`, `fmod`, `pi`, `e` and the rest,
  mapped to the CUDA functions of the same name, also through
  `from math import ...`.
- **Your own functions**, called from the kernel. They become device
  functions, may return values, recurse, take default and keyword arguments,
  and may live in another module. Lambdas inside the kernel work too.
- **Module-level constants** such as `TILE = 16`.
- **Shared memory**: `buf = shared(numpy.float64, 256)` declares a
  `__shared__` array for the block; `syncthreads()` is the barrier.
- **Atomics**: `atomic_add(a, i, v)` adds `v` to `a[i]` indivisibly and returns
  the value it replaced, on every integer and float dtype.
- **Indices are Python's.** `a[-1]` is the last element, on every axis and on
  lists and tuples. An index outside the array raises `IndexError` from
  `launch`, naming the axis and the kernel, and nothing is written. The check
  costs a comparison per axis; `hybridizer.compile(hc, boundscheck=False)` compiles a
  kernel without it once its indices are known good.
- **`assert` and `raise`** reach Python: `launch` raises the exception the
  kernel named, with its message and the line it was written on, and the GPU
  stays usable. The thread that raised stops there; the others finish, so the
  arrays may hold partial results. An exception class of your own arrives as
  `RuntimeError` with its name in the message.

### Things worth knowing

- **Annotate scalar parameters you compute with.** Unannotated, a scalar is a
  boxed Python value: comparisons and `+ - *` work on it, but `//` does not
  compile. `def k(n: int, scale: float, out)` is the fix.
- **Annotate arrays in a kernel that computes.** Unannotated, every `a[i]`
  asks the array for its dtype and hands back a boxed value, and the
  arithmetic around it is done on boxes. `a: NDArray[numpy.float32]` makes
  the read a load and the arithmetic the machine's -- about twice as fast on
  a matrix product or a wide blur. The element type is numpy's own name for
  it (`float64`, `float32`, `int64`, `int32`, `int16`, `int8`, `uint64`,
  `uint32`, `uint16`, `uint8`, `bool_`), and `launch` refuses an array of any
  other dtype by name. A buffer from `shared(numpy.float32, 256)` is typed
  already.
- **Array indices must be integers**, as in numpy. `a[i / 2]` is refused when
  the kernel is compiled, with a message saying so; write `a[i // 2]` or
  `a[int(x)]`.
- **Shared memory sizes are literals**: `shared(numpy.float64, 256)`, not
  `shared(numpy.float64, n)`. Launch with a block size that matches.
- **`syncthreads()` must be reached by every thread** of the block, so keep it
  outside any `if` that depends on the thread index.
- **Import what a kernel uses at the top of its module.** A kernel sees the
  names of the module it is written in -- its imports, functions and
  constants -- but not the local variables of a function around it. An
  `import` placed inside a function is one of those locals, and the kernel is
  refused with `'threadIdx' is not a name this kernel can see`.
- **A kernel returns nothing**; it writes its results into arrays. The
  functions it calls can return values.
- **Not supported on the device:** `dict`, f-strings, `try`/`except`, `with`,
  `global`, `del`, and Python objects passed in other than numbers and numpy
  arrays.

When something is not supported, `processfunction` raises an error that names
the construct, rather than the kernel crashing on the GPU.

## Troubleshooting

Start with `python doctor.py`: it stops at the first problem and prints the
fix. The usual cases:

| Symptom | Cause and fix |
|---|---|
| `nvidia-smi` not found, or no GPU reported | No NVIDIA driver, or no GPU visible. Install the driver; in Docker add `--gpus all`; in WSL install the driver on Windows |
| `init` raises with `CUresult 100` | No CUDA device is visible to this process; check `CUDA_VISIBLE_DEVICES` |
| `init` raises with `CUresult 999` or `3` | The driver needs a reboot after an update, or the GPU is in a bad state |
| `unsupported toolchain`, or error `222`, at `compile` | The driver is older than the NVRTC that compiled the kernel. Update the driver to R580 or newer |
| `compile` says NVRTC could not be loaded | Run `pip install -r requirements.txt` again, in the environment you run from |
| `init` says the CUDA driver could not be loaded | The driver's own library (`nvcuda.dll`, `libcuda.so.1`) was not found: install the NVIDIA driver |
| `hybridizer is not installed` | `pip install -r requirements.txt`, in the virtual environment you run from |
| pip tries to *build* hybridizer, and fails | There is no wheel for your platform or Python: use Windows x64 or Linux x86_64 with CPython 3.9 to 3.14 |
| `not implemented: ...` or `invalid argument: ...` from `processfunction` | A construct hybridizer cannot translate. The message names it; see "Things worth knowing" |
| `launch: the kernel failed: CUDA_ERROR_LAUNCH_FAILED (CUresult 719)` | The kernel stopped on the GPU: a float index whose type was only known at run time, a value of the wrong type, or an index out of bounds in a kernel compiled without the check. Restart Python: the GPU context does not survive it |

## For AI agents

To try the samples non-interactively, from a fresh clone of this repository:

1. Create and activate a virtual environment (commands in "Quick start"), then
   run `pip install -r requirements.txt`. `hybridizer`, `numpy` and
   `nvidia-cuda-nvrtc` install from wheels; no compiler is involved.
2. Run `python doctor.py`. Exit code 0 and a last line starting with `Ready.`
   mean the machine works. Otherwise the `[FAIL]` line and the `To fix:` text
   after it say what is wrong. A missing GPU or driver cannot be fixed from
   Python: report it rather than retrying.
3. Run `python run_all.py`. Success is exit code 0 and `N of N samples
   passed`. Each sample prints one line, `<name> ok <details>`, or `FAILED`
   followed by its last lines of output, or `skipped` and why when the GPU
   cannot run it (the histogram on Metal: no 64-bit atomics); a skipped
   sample is not a failure.
4. To write a kernel, start from the program in "Writing your own kernel" and
   follow "Things worth knowing": annotate scalars, use integer indices, give
   shared memory a literal size. `print(hc["source"])` after `processfunction`
   shows the generated CUDA, which is the quickest way to understand an error.

## About these samples

They live with the package they exercise, in
[hybridizer-python-gpu](https://github.com/hybridizer-io/hybridizer-python-gpu),
and `requirements.txt` pins the version published with each release. Issues
and questions are welcome there.

Hybridizer also compiles C# and .NET code to CUDA: see
[hybridizer-basic-samples](https://github.com/hybridizer-io/hybridizer-basic-samples)
and the documentation at [docs.hybridizer.io](https://docs.hybridizer.io/).

The samples are under the MIT license; see [LICENSE](../LICENSE).
