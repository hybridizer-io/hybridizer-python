---
id: getting-started
title: Getting Started with Python
sidebar_label: Getting Started
sidebar_position: 2
description: Install hybridizer-python, check your machine, run the samples and write a first GPU kernel in Python.
keywords: [Hybridizer, Python, install, pip, samples, doctor, GPU]
---

# Getting Started with Python

## Requirements

You need **CPython 3.9 to 3.15 (64-bit)** and one of:

| | NVIDIA (CUDA) | AMD (HIP) | Apple (Metal) |
|---|---|---|---|
| GPU | Compute capability 7.5 or newer: Turing, Ampere, Ada, Hopper, Blackwell (RTX 20xx and later, T4, A100, L4, H100…) | Tested on Radeon RX 9060 XT (Linux) and Radeon 610M (Windows) | Apple Silicon, M1 or later |
| Runtime | NVIDIA driver **R580 or newer** (the one that supports CUDA 13.0) | ROCm 7 on Linux, AMD driver and HIPRTC on Windows | Part of macOS |
| OS | Windows 10/11 x64, or Linux x86_64 with glibc 2.28+ (Ubuntu 20.04+, Debian 11+, RHEL/Rocky 8+). WSL2 works | Linux x86_64 or Windows 11 x64 | macOS 15 or later |

What you do **not** need:

- **A GPU toolkit.** On NVIDIA, NVRTC comes from the `nvidia-cuda-nvrtc` package that pip installs with hybridizer (a CUDA 13 toolkit, if present, is the fallback). ROCm brings its own compiler, and Metal's is part of macOS.
- **A C++ compiler.** Wheels are prebuilt for Windows x64, Linux x86_64 and macOS 15 arm64. Anywhere else pip builds from source, which needs a C++ compiler but no GPU toolkit.

### Getting the GPU runtime

- **NVIDIA** — install the driver from [nvidia.com/drivers](https://www.nvidia.com/Download/index.aspx) or your distribution (`sudo ubuntu-drivers install`). Under **WSL2**, install the normal Windows driver on the Windows side, not a Linux driver inside WSL. In **Docker**, install the NVIDIA Container Toolkit and run with `--gpus all`.
- **AMD** (Linux) — install ROCm 7 following [AMD's instructions](https://rocm.docs.amd.com) and add your user to the `video` and `render` groups. In Docker: `--device /dev/kfd --device /dev/dri`.
- **AMD** (Windows) — install the display driver and follow [AMD on Windows](#amd-on-windows) in your Python environment.
- **Apple** — nothing to install.

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install hybridizer-python numpy
```

```python
import hybridizer
print(hybridizer.backends())   # each backend: usable or not, and why
print(hybridizer.devices())    # every GPU, in the order they are tried
```

### AMD on Windows

The AMD display driver must provide `amdhip64_6.dll` or `amdhip64_7.dll` in
`System32`. For the HIPRTC compiler, install [AMD's Windows SDK core wheel](https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/) in the same environment as Hybridizer.

```powershell
python -m pip install https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl
python -c "import hybridizer as h; print(h.backends()); h.init('hip'); print(h.devices())"
```

If you already have the HIP SDK, set `HIP_PATH` or `ROCM_PATH` to its root
before starting Python. Hybridizer looks for HIPRTC in the SDK's `bin`
directory before checking the wheel.

On a laptop with both NVIDIA and AMD graphics, set
`$env:HYBRIDIZER_BACKEND = "hip"` in PowerShell or call
`hybridizer.init("hip")` before the first kernel. Otherwise CUDA takes
precedence. We tested the Radeon 610M (`gfx1036`) with HIP runtime 6.4 and
`hiprtc0702.dll`. This model is outside [AMD's supported Windows GPU list](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html).

## Run the samples

The repository ships self-checking samples and a diagnostic script:

```bash
git clone https://github.com/hybridizer-io/hybridizer-python.git
cd hybridizer-python/samples
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python doctor.py      # checks backends, GPUs, runs a kernel; says what to fix
python run_all.py     # runs every sample; exit code = number of failures
```

On Windows (PowerShell): `py -m venv .venv; .venv\Scripts\Activate.ps1`, then the same commands.

`run_all.py` ends with `24 of 24 samples passed` on CUDA and HIP. On Metal it reports `23 of 23 samples passed, 1 skipped on this backend` because Apple GPUs lack the 64-bit atomics the histogram needs.

To compare a GPU loop with multicore NumPy, run
`python 3.Maths/inventory.py --benchmark` from the samples directory.
The inventory, backtest and viewshed examples check every result and
time three ways of handling the arrays. The mapped and copied runs
return the result to Python. The resident run keeps it on the GPU.

| Sample | What it shows |
|---|---|
| `1.Simple/vector_add.py` | A single independent loop with `@parallel` |
| `1.Simple/reduction.py` | Shared memory, `syncthreads()`, one partial sum per block |
| `1.Simple/histogram.py` | `atomic_add()` |
| `1.Simple/kmeans.py` | k-means in one `@parallel` function: the assignment on the GPU, the centroid update and the convergence test in NumPy |
| `2.Imaging/mandelbrot.py` | 2D grid, a device function, `complex` on the device |
| `2.Imaging/box_blur.py` | A stencil over a 2D array, `range()` with negative bounds, `min`/`max` clamping |
| `2.Imaging/viewshed.py` | One sightline per pixel, stopping at the first obstruction. Writes `viewshed.ppm` |
| `2.Imaging/raymarch.py` | Ray marching, one pixel per thread: `while`, `break` and `if` per pixel, device functions, `--single` for FP32 on Metal |
| `3.Maths/matrix_multiply.py` | Tiled matrix product in shared memory, `NDArray[numpy.float64]` annotations |
| `3.Maths/inventory.py` | Each thread simulates one reorder policy over 1,024 days |
| `3.Maths/heat_diffusion.py` | 2,000 stencil steps on a grid kept in GPU memory with `device_array`, against numpy arrays mapped or copied at every launch; writes an animated `heat_diffusion.png` |
| `3.Maths/monte_carlo_heat.py` | Random walks, timed in serial CPython, across CPU processes, and on the GPU |
| `3.Maths/bitcoin.py` | Offline replay of Bitcoin block 840,000's nonce search: an explicit grid-stride kernel, `@parallel` and its lowered kernel, compared (`--compare`) |
| `3.Maths/nbody.py` | Direct-sum N-body: all n² pairs as two plain loops, bodies kept in GPU memory, `--single` for FP32 on Metal; writes an animated `nbody.png` |
| `3.Maths/sparse_cg.py` | Conjugate gradients on a CSR matrix: inner loop bounds read from data, solver state kept in GPU memory |
| `4.Finance/black_scholes.py` | `math.log/sqrt/exp/erf` on the device, put-call parity check |
| `4.Finance/backtest.py` | Triangular `prange` loops test every short and long moving-average pair |
| `4.Finance/asian_monte_carlo.py` | Asian call priced with vectorized NumPy and on the GPU, same paths |
| `4.Finance/scenario_cube.py` | A cube of Monte Carlo scenarios generated once in GPU memory with `device_empty`, and a book of 27 options priced on it |
| `4.Finance/implied_vol.py` | Implied volatility by Newton: a `while` loop per option that exits when that option has converged |
| `4.Finance/american_binomial.py` | American puts on binomial trees, one option per thread, backward induction with early exercise |
| `5.Comparisons/numba_cupy.py` | One Mandelbrot kernel written for Hybridizer, Numba and CuPy; Numba and CuPy are optional |

Add `--source` to any sample to print the code generated for your GPU. The `notebooks/` directory has a guided tour of the API and of the language reference.

### What to expect

Monte Carlo heat equation, 230,400 walks (median of three runs, from `monte_carlo_heat.py`):

| Backend and GPU | CPython (1 thread) | CPython (8 processes) | GPU | GPU vs. 8 processes |
|---|---:|---:|---:|---:|
| CUDA · GeForce RTX 3060 Ti | 2,253.70 ms | 318.52 ms | 1.23 ms | 260× |
| HIP · Radeon RX 9060 XT | 2,292.64 ms | 316.71 ms | 1.54 ms | 205× |
| Metal · Apple M5 Pro | 1,302.84 ms | 186.63 ms | 3.72 ms | 50× |

## Your first kernel

Mark a loop whose iterations are independent with `@hybridizer.parallel`. A complete program; save it in a Python file (Hybridizer reads the function's source) and run it:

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
assert numpy.allclose(y, expected)
print("saxpy ok")
```

The first call compiles the loop for the GPU; later calls reuse it, even when `n` changes. numpy arrays are mapped into the GPU's address space for the call, so the result is in `y` when it returns. [Parallel loops](./writing-kernels#parallel-loops) covers `prange`, nested loops and the options.

## Explicit kernels and `launch`

`@parallel` chooses the grid for you. To choose it yourself, and to use thread indices, shared memory or atomics, write the kernel as a function of `threadIdx`, `blockIdx`, `blockDim` and `gridDim`, and run the three steps:

```python
import numpy
import hybridizer
from hybridizer import blockDim, blockIdx, gridDim, threadIdx


def saxpy(n: int, a: float, x, y):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        y[i] = a * x[i] + y[i]
        i += blockDim.x * gridDim.x


hybridizer.init()                                  # optional: the first call that needs a GPU picks one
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

numpy arrays are mapped into the GPU's address space for the launch, so the result is in `y` when `launch` returns.

The three calls:

| Call | Does | Returns |
|---|---|---|
| `processfunction(f, target=None, precision=None)` | Transcodes the Python function for the active backend (or `target`) | The kernel dict, with `source` |
| `compile(hc, boundscheck=True)` | Compiles the source for the GPU | The dict, with `binary` |
| `launch(hc, gx, gy, gz, bx, by, bz, shared, stream, *args, arrays="map")` | Runs the kernel | — (results are in the arrays) |

## Next Steps

- [Writing Kernels](./writing-kernels) — `@parallel` loops, annotations, arrays, shared memory, atomics, errors
- [Backends & Precision](./backends) — Choosing the GPU, Metal, the python backend
- [Troubleshooting](./troubleshooting)
