# Hybridizer Python samples

Run independent iterations of a Python loop on an NVIDIA, AMD or Apple
GPU with [Hybridizer](https://pypi.org/project/hybridizer-python/).
Each sample checks its result against a CPU reference.

```python
from hybridizer import parallel

@parallel
def vector_add(n: int, a, b, c):
    for i in range(n):
        c[i] = a[i] + b[i]
```

Call `vector_add(n, a, b, c)` directly. Hybridizer compiles the loop for the
selected GPU on the first non-empty call. To keep setup and return values
in the same function, use `prange` to select one or more loops. See
[Parallel loops](#parallel-loops) for both forms and a two-dimensional example.

## Quick start

You need Python 3.9 or newer and one of:

- an NVIDIA GPU with its driver, on Linux or Windows;
- an AMD GPU with the ROCm 7 runtime, on Linux;
- a Mac with Apple Silicon and macOS 15 or later, which needs nothing more.

The release wheels include the compiled extension. For a development
checkout, [install the matching source tree](#installing-hybridizer).
The samples pick the first usable backend in the order CUDA, HIP, Metal
(see [Choosing the GPU](#choosing-the-gpu)).

**Linux or macOS**

```bash
git clone https://github.com/hybridizer-io/hybridizer-python.git
cd hybridizer-python/samples
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python doctor.py
python run_all.py
```

**Windows** (PowerShell)

```powershell
git clone https://github.com/hybridizer-io/hybridizer-python.git
cd hybridizer-python\samples
py -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python doctor.py
python run_all.py
```

`doctor.py` checks the machine step by step -- the backends it finds, the
GPUs they see, a kernel run on the one chosen -- and says what to fix if
something is missing. `run_all.py` runs every sample and ends with
`13 of 13 samples passed` (on Metal, `12 of 12 samples passed, 1 skipped on
this backend`: Apple GPUs have no 64-bit atomics, which the histogram needs).

## Requirements

| | |
|---|---|
| | NVIDIA (CUDA) | AMD (HIP) | Apple (Metal) |
|---|---|---|---|
| GPU | Compute capability 7.5 or newer: Turing, Ampere, Ada, Hopper, Blackwell (GeForce RTX 20xx and later, T4, A100, L4, H100...) | One that ROCm 7 supports (tested on a Radeon RX 9060 XT, gfx1200) | Apple Silicon, M1 or later |
| Runtime | NVIDIA driver **R580 or newer**, the one that supports CUDA 13.0 (`nvidia-smi` prints its version) | ROCm 7, in `ROCM_PATH` or `/opt/rocm` | Part of macOS |
| OS | Windows 10/11 x64, or Linux x86_64 with glibc 2.28 or newer (Ubuntu 20.04+, Debian 11+, RHEL/Rocky 8+). WSL2 works | Linux x86_64 | macOS 15 or later |
| Python | CPython 3.9 to 3.15, 64-bit | the same | the same |

On a Mac a float is a binary64 done in software (Apple GPUs have no double),
with Python's results bit for bit: arithmetic-bound kernels run slower than
on a GPU with a double unit, memory-bound ones barely notice. Apple GPUs have
no 64-bit atomics either, which is why the histogram sample says it is
skipped there.

What you do **not** need:

- **A GPU toolkit.** On NVIDIA, NVRTC, the compiler hybridizer uses at run
  time, comes from the `nvidia-cuda-nvrtc` package that pip installs along
  with hybridizer (a CUDA 13 toolkit, if there is one, is the fallback). ROCm
  brings its own compiler, and Metal's is part of macOS.
- **A C++ compiler or Visual Studio.** The wheels on PyPI are prebuilt.

### Getting the GPU runtime

**NVIDIA**

- **Windows, or a Linux desktop:** download the driver from
  [nvidia.com/drivers](https://www.nvidia.com/Download/index.aspx), or use your
  distribution's package (`sudo ubuntu-drivers install` on Ubuntu).
- **WSL2:** install the normal Windows driver, on the Windows side. Do not
  install a Linux driver inside WSL; `nvidia-smi` works in WSL as soon as the
  Windows driver is there.
- **Docker:** install the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  on the host and run the container with `--gpus all`.
- **Cloud:** any NVIDIA GPU instance with a current driver image.

**AMD** (Linux)

- Install ROCm 7 by [AMD's instructions](https://rocm.docs.amd.com), and add
  your user to the `video` and `render` groups.
- **Docker:** run the container with `--device /dev/kfd --device /dev/dri`.
- Device `print` needs PCIe atomics between the host and the GPU; on a slot
  without them (a chipset's), it is refused at launch. Everything else works.

**Apple**

- Nothing to install: Metal is part of macOS 15 and later, on Apple Silicon.

## Installing hybridizer

For a development checkout, install the matching package from the repository
root with `python -m pip install . numpy` before running the samples. This
builds the extension locally and requires a C++ compiler. Older wheels may
lack `@parallel` or `prange`.

For a published release, install the matching wheels from this directory.

```bash
pip install -r requirements.txt
```

That installs `hybridizer`, `numpy`, and on Linux and Windows
`nvidia-cuda-nvrtc`. To use hybridizer in a project of your own:

```bash
pip install hybridizer-python numpy
```

Wheels are published for Windows x64, Linux x86_64 and macOS 15 arm64.
Anywhere else pip falls back to building from source, which needs a C++
compiler and no GPU toolkit.

## The samples

| Sample | What it shows |
|---|---|
| [`1.Simple/vector_add.py`](1.Simple/vector_add.py) | A single independent loop with `@parallel` |
| [`1.Simple/softmax.py`](1.Simple/softmax.py) | Two `prange` loops sharing an array, with a NumPy sum between them |
| [`1.Simple/reduction.py`](1.Simple/reduction.py) | Sum of 10 M values: shared memory, `syncthreads()`, one partial sum per block |
| [`1.Simple/histogram.py`](1.Simple/histogram.py) | 10 M values into 256 bins, and a total that finishes on the device: `atomic_add()` |
| [`2.Imaging/mandelbrot.py`](2.Imaging/mandelbrot.py) | Two parallel loops with `collapse=2`, a device function, complex arithmetic. Writes `mandelbrot.pgm` |
| [`2.Imaging/box_blur.py`](2.Imaging/box_blur.py) | Two nested `prange` loops over pixels, sequential `range` loops over neighbours, `min`/`max` clamping |
| [`3.Maths/matrix_multiply.py`](3.Maths/matrix_multiply.py) | Tiled matrix product in shared memory, an `n: int` parameter, arrays annotated `NDArray[numpy.float64]` |
| [`3.Maths/monte_carlo_heat.py`](3.Maths/monte_carlo_heat.py) | Random walks for the heat equation, timed in serial CPython, across CPU processes with CPython and NumPy, and on the GPU |
| [`3.Maths/heat_diffusion.py`](3.Maths/heat_diffusion.py) | 2,000 stencil steps on a grid kept in GPU memory with `device_array`, against numpy arrays mapped or copied at every launch and against NumPy on the CPU; writes an animated `heat_diffusion.png` |
| [`4.Finance/black_scholes.py`](4.Finance/black_scholes.py) | Allocate typed arrays in Python, price options with `prange`, return calls and puts and check put-call parity |
| [`4.Finance/covariance.py`](4.Finance/covariance.py) | Triangular `prange` loops compute each covariance once and fill both halves of a symmetric matrix |
| [`4.Finance/asian_monte_carlo.py`](4.Finance/asian_monte_carlo.py) | Arithmetic-average Asian call, priced with vectorized NumPy on one and on all cores, and on the GPU, using the same paths |
| [`4.Finance/scenario_cube.py`](4.Finance/scenario_cube.py) | A cube of Monte Carlo scenarios generated once in GPU memory with `device_empty`, and a book of 27 options priced on it, against numpy arrays mapped or copied at every launch and against NumPy on the CPU |

Run one, from any directory:

```bash
python 1.Simple/vector_add.py
```

```
vector_add               ok      1048576 elements in 8.1 ms (incl. transfers)
```

Add `--source` to also print the source hybridizer generated from the Python
function, in the language of the GPU it ran on -- CUDA, HIP or Metal:

```bash
python 1.Simple/vector_add.py --source
```

Or run them all. Each sample runs in its own process, and the exit code is the
number of failures:

```bash
python run_all.py
```

### What the GPU is compared with

Four samples time the same work on the CPU: what you would write without a
GPU, on every core it helps to use. That is NumPy in worker processes working
on shared memory -- Python's lock keeps threads well behind on the Monte Carlo
work -- except for the heat stencil, where the bands wait for each other after
every step and threads are faster than processes. How many processes or
threads, and how large a slice, depends on the machine, so each sample tries
several and keeps the fastest. Starting the processes and that search are
outside the timings; `--cpu-workers` (`--cpu-threads` for the stencil) fixes
the number instead. It is NumPy, not C++ or Numba, which would be faster.

The tables below give, for each configuration, the fastest of the runs made
(two or more):

| Name in the tables | GPU | CPU of that machine |
|---|---|---|
| CUDA · RTX 3060 Ti | NVIDIA GeForce RTX 3060 Ti | Ryzen 7 5800X, 16 threads |
| HIP · RX 9060 XT | AMD Radeon RX 9060 XT | the same machine |
| CUDA · RTX 4070 Laptop | NVIDIA GeForce RTX 4070 Laptop, Windows | Ryzen 9 7845HX, 24 threads |
| Metal · M5 Pro | Apple M5 Pro | M5 Pro, 18 cores |

The two cards of the first machine are not connected alike. The RTX 3060 Ti is
on eight lanes of the CPU and moves 7 to 12 GB/s to and from the host; the
RX 9060 XT is in a chipset slot, two lanes wide, and moves 0.8 GB/s. Where a
timing includes large transfers, it measures that slot more than the card.

### Benchmarking Monte Carlo on the CPU and GPU

```bash
python 3.Maths/monte_carlo_heat.py
```

Inspired by the C# `MonteCarloHeatEquation` sample in
`hybridizer-basic-samples`, this estimates the steady-state temperature of a
square. Walks start at each interior point and stop at the boundary. The
average temperature at their exit points estimates the starting temperature.
Setting the boundary to `x / side` gives the same exact solution inside the
square, so the sample can also check the Monte Carlo error.

Serial CPython, a pool of CPython processes, and the GPU all use the same
batch function and seeds. NumPy cannot run that function on arrays, so its
processes run the same walks written for it: a vector of batches, each
starting its next walk as soon as one reaches the edge. Each version simulates
230,400 walks by default, and the sample checks that every batch produces the
same integer sum.

The comparison uses the median of three timed runs. The pools reuse their
workers and the CPU time includes sending tasks and collecting results. The
first run of the CPython pool, including worker startup, is reported
separately. The GPU time includes the synchronous launch and making its
results available on the host. GPU warm-up and compilation are outside that
median.

| Backend and GPU | CPython (1 thread) | CPython (all cores) | NumPy (fastest) | GPU | GPU vs. fastest CPU |
|---|---:|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | 2,293 ms | 259 ms | 100 ms | 1.18 ms | 85× |
| HIP · RX 9060 XT | 2,293 ms | 259 ms | 100 ms | 1.55 ms | 65× |
| CUDA · RTX 4070 Laptop | 6,401 ms | 521 ms | 257 ms | 7.95 ms | 32× |
| Metal · M5 Pro | 1,461 ms | 108 ms | 35 ms | 3.68 ms | 9.6× |

With `--cpu-workers 1`, the sample skips the CPython pool and runs NumPy in
one process. Use `--walks-per-batch` and `--repeats` to change the workload
and the number of timed runs. `HYBRIDIZER_BACKEND=python` uses a smaller
workload to verify the same kernel on a machine without a GPU.

### Pricing an Asian call with Monte Carlo

```bash
python 4.Finance/asian_monte_carlo.py --paths 262144
```

Based on the C# `AsianMonteCarlo` sample in `hybridizer-basic-samples`, this
prices a call whose payoff depends on the average spot over 512 steps of a
risk-neutral binomial model. It uses the model and deterministic draws from
the C# sample's FP64 reference. Both NumPy and the GPU use FP64 for the full
recurrence. The script checks the payoff of every path and reports the
discounted price and its Monte Carlo standard error. With 262,144 paths the
price is `5.785222` and the standard error is `0.015657`.

The timings are medians of three runs and include the host calculation of
the price and standard error. The GPU timing includes the synchronized
launch and host access to the payoffs. The multiprocessing timing includes
task dispatch and collection. Seed generation, GPU compilation, and warm-up
are outside the timings. Use `--cpu-workers` to fix the number of NumPy
processes, or `HYBRIDIZER_BACKEND=python` to check the kernel without a GPU.

| Backend and GPU | NumPy (1 process) | NumPy (fastest) | GPU | GPU vs. fastest CPU |
|---|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | 459 ms | 59 ms | 3.77 ms | 16× |
| HIP · RX 9060 XT | 459 ms | 59 ms | 4.96 ms | 12× |
| CUDA · RTX 4070 Laptop | 1,027 ms | 125 ms | 28.4 ms | 4.4× |
| Metal · M5 Pro | 202 ms | 21 ms | 7.2 ms | 3.0× |

### Keeping the data on the GPU between launches

```bash
python 3.Maths/heat_diffusion.py
```

Heat diffuses across a 1024 x 1024 plate for 2,000 explicit
finite-difference steps: one launch per step, each reading the whole grid
and writing the next. Every 100 steps a second kernel reads the grid and
sends back one peak temperature per column. That is the shape of work where
moving the data costs more than computing with it, and the sample runs it
three ways with the same two kernels:

- **numpy mapped**, the default for `@parallel` calls. The GPU accesses the
  two grids in host memory at every step.
- **numpy copied**, using `.with_options(arrays="copy")`. The grids travel to
  the GPU and back at every step, about 24 MB per step at this size.
- **device arrays**: `u = hybridizer.device_array(plate)` copies the grid to
  GPU memory once. `launch` takes `u` wherever it takes a numpy array and
  moves nothing for it, so a step is only the kernel, and swapping the two
  buffers is swapping two Python names. The peak kernel reads the same
  resident grid; only its 8 KB of peaks come back. `u.to_host()` reads the
  grid once, at the end.

```python
u, v = hybridizer.device_array(plate), hybridizer.device_array(plate)
for n in range(steps):
    diffuse(side, side, ALPHA, u, v)   # both buffers stay on the GPU
    u, v = v, u
result = u.to_host()
```

NumPy on the CPU then takes the same steps, the plate cut into bands of rows
shared between threads; it must agree to rounding (a GPU may fuse a multiply
and an add).

The three GPU runs must give the same grid and the same peaks, to the bit. The
plate starts as one sine mode, which the discrete scheme multiplies by the
same factor at every step, so the sample also checks the final grid against
the exact answer. Timings include, for the device arrays, the copy to the GPU
and the one back. Use `--side`, `--steps` and `--every` to change the
workload; `HYBRIDIZER_BACKEND=python` runs a 24 x 24 plate for 20 steps.

Last, hot discs of five sizes on a cold 256 x 256 plate diffuse on the GPU
for 2,500 steps. The grid stays in device memory throughout, and
`u.to_host()` reads it back only for the 48 frames of an animation, closer
together early on, where heat moves fast. They are written as an animated
PNG, `heat_diffusion.png`, in the working directory, on one colour scale from
black (cold) to white (hot): the smallest disc is gone within 200 steps,
while the largest is still warm at the end. The file is written with the
standard library alone, a palette image of about 400 KB; a browser animates
it, and a viewer that does not shows the first frame. The sample checks that
no cell ever gets hotter than the hottest one before it, or colder than the
edges.

| Backend and GPU | numpy mapped | numpy copied | device arrays | CPU (NumPy) | vs. mapped | vs. copied | vs. CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | 4,799 ms | 6,493 ms | 229 ms | 1,711 ms | 21× | 28× | 7.5× |
| HIP · RX 9060 XT | 27,787 ms | 65,251 ms | 408 ms | 1,711 ms | 68× | 160× | 4.2× |
| CUDA · RTX 4070 Laptop | 10,542 ms | 11,171 ms | 443 ms | 6,559 ms | 24× | 25× | 15× |
| Metal · M5 Pro | 1,354 ms | 3,593 ms | 950 ms | 1,570 ms | 1.4× | 3.8× | 1.7× |

A discrete GPU reads a mapped array across the PCIe bus, at every access, and
a copied one crosses it twice per launch: there, launching on numpy arrays can
be slower than not using the GPU at all. On a Mac the memory is unified and no
mode crosses a bus: the difference between them is the work `launch` does at
each call to map or copy the arrays.

### Pricing a book on scenarios kept on the GPU

```bash
python 4.Finance/scenario_cube.py --table
```

A risk engine generates its market scenarios once and prices every trade of
the book on the same ones. Here one kernel simulates 65,536 paths of
geometric Brownian motion over the 252 trading days of a year, into a cube
of spot prices of about 133 MB. A second kernel prices one instrument from
it -- a European, an arithmetic Asian or an up-and-out call (barrier 140),
at strikes from 80 to 120 -- and is launched for each of the book's 27
instruments, each launch reading the whole cube. The sample runs it three
ways with the same two kernels:

- **numpy mapped**, the default for `@parallel` calls. The GPU accesses the
  cube in host memory for each instrument.
- **numpy copied**, using `.with_options(arrays="copy")`. The simulation
  copies the cube back to the host (`Out`). Each pricing call copies it to
  the GPU (`In`).
- **device array**: `cube = hybridizer.device_empty(...)` gives it GPU
  memory once, with nothing copied into it. The simulation writes into it, every pricing launch reads it
  where it is, and only each instrument's 512 KB of payoffs comes back.

```python
cube = hybridizer.device_empty((steps + 1, paths))       # float64, uninitialised
simulate(paths, steps, drift, shock, seeds, cube)
prices = []
for kind, strike in BOOK:                     # the cube never moves
    prices.append(price(paths, steps, kind, strike, BARRIER, discount, cube, payoffs))
```

In `simulate`, `@parallel` distributes the outer `range(paths)`. In `price`,
`prange(paths)` distributes the payoff calculation. Python then computes
and returns the mean and standard error for that instrument.

The cube is laid out `[step, path]`, so that neighbouring threads, one path each, read
neighbouring cells.

NumPy on the CPU then does the same work in processes sharing the cube: the
same draws, the cube written to memory and read again for each instrument (a
European only needs its last row).

The three GPU runs must give the same prices, to the bit, and the CPU the same
to 1e-9. They are also checked
against numpy pricing the same cube, read back once with `to_host()`; the
European calls against Black-Scholes, within four standard errors (the
scheme is exact for GBM, so there is no discretisation bias); and every
up-and-out call against the European call at its strike, which it cannot
exceed. `--table` prints the book: each price, its standard error, and
Black-Scholes. Use `--paths` and `--steps` to change the workload;
`HYBRIDIZER_BACKEND=python` runs 256 paths of 12 steps.

Each timing covers the whole book: allocating the cube, simulating it, and
the 27 pricing launches with their means and standard errors. Compilation
and a warm-up run are outside it. The CPU needs its 133 MB cube in shared
memory: in a Docker container, run with `--shm-size=1g`, or the sample skips
the CPU.

| Backend and GPU | numpy mapped | numpy copied | device array | CPU (NumPy) | vs. mapped | vs. copied | vs. CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | 459 ms | 421 ms | 35 ms | 151 ms | 13× | 12× | 4.3× |
| HIP · RX 9060 XT | 7,195 ms | 4,732 ms | 45 ms | 151 ms | 159× | 105× | 3.3× |
| CUDA · RTX 4070 Laptop | 859 ms | 569 ms | 67 ms | 576 ms | 13× | 8.5× | 8.6× |
| Metal · M5 Pro | 228 ms | 500 ms | 193 ms | 90 ms | 1.2× | 2.6× | 0.5× |

On this book the CPU beats one of the four GPUs, the M5 Pro's, which has no
hardware `float64`, by two times. The RX 9060 XT's mapped and copied timings
are mostly its slot; with the cube on the card it is close to the others.
Every backend prices the book the same: at the money, 11.351 for the European
call, 6.408 for the Asian and 4.443 for the up-and-out. On a Mac the memory is
unified, so the cube crosses no bus in any mode, and what the device array
saves is the work `launch` does at each call to map or copy it.

## Choosing the GPU

Nothing to do: the first call that needs a GPU picks the first usable of
CUDA, HIP and Metal, in that order, and on that backend the GPU with the most
memory. To see what is there and what was chosen:

```python
import hybridizer
print(hybridizer.backends())   # each backend: usable or not, and why
print(hybridizer.devices())    # every GPU, in the order they are tried
```

To choose, before anything else runs: `hybridizer.init("hip", device=1)` in
the program, or the environment variables `HYBRIDIZER_BACKEND=hip` and
`HYBRIDIZER_DEVICE=1`, which also apply to the samples:

```bash
HYBRIDIZER_BACKEND=hip python run_all.py
```

Without a GPU, `HYBRIDIZER_BACKEND=python` runs the samples on the CPU, in
the interpreter, one GPU thread at a time. Some examples use a smaller
workload here, including a 200x200 matrix product. Select this backend
explicitly to check a kernel's algorithm and threading or step through it
with pdb. See [The python backend](../docs/architecture.md#the-python-backend).

## Parallel loops

Save this program in a Python file so that Hybridizer can read its source.

```python
import numpy
from hybridizer import In, parallel


@parallel
def saxpy(n: int, a: float, x: In, y):
    for i in range(n):
        y[i] = a * x[i] + y[i]


n = 1 << 20
x, y = numpy.random.rand(n), numpy.random.rand(n)
expected = 2.0 * x + y
saxpy(n, 2.0, x, y)
numpy.testing.assert_allclose(y, expected)
```

Each iteration can run in any order. Here it updates just its own
`y[i]`. You are responsible for that independence, including when arrays
share storage. A recurrence such as `y[i] = y[i - 1] + x[i]` needs an
ordered loop. In [scenario_cube.py](4.Finance/scenario_cube.py), for
example, paths run in parallel while the steps of each path stay in order.

If the function also needs to allocate or return a result, keep `@parallel`
and explicitly mark the loop with `prange`. Here Python allocates the
output once, waits for all iterations to finish and returns the array.

```python
from hybridizer import prange

@parallel
def scaled(x, a: float):
    y = numpy.empty_like(x)
    for i in prange(len(x)):
        y[i] = a * x[i]
    return y

numpy.testing.assert_allclose(scaled(x, 2.0), scaled.__wrapped__(x, 2.0))
```

`prange` accepts the same arguments as `range`, including a start and a
negative step. Outside `@parallel` it returns a normal Python range.
Inside `@parallel`, an enclosing `range` runs in
Python and reaches the parallel loop once per iteration. A `range` inside
the marked loop runs sequentially on the device. See
[Black-Scholes](4.Finance/black_scholes.py) for two returned arrays and
[heat diffusion](3.Maths/heat_diffusion.py) for a column scan followed by
a NumPy reduction.

You can use several `prange` loops in one function. In
[softmax.py](1.Simple/softmax.py) the first loop computes weights.
Python sums them once, then the second loop divides each weight by the
sum. The loops can use the same index name. Each iteration has its own
local variables, so use an array to pass results to the next loop.
For `arrays="copy"`, keep intermediate arrays read-write. An `Out`
annotation would skip copying their contents to the GPU on each call.

For independent pixels, two nested `prange` loops run in one launch.
The inner loop maps to x and the outer one to y. A third outer loop
can distribute planes of a volume along z. In
[box_blur.py](2.Imaging/box_blur.py) the two `range` loops inside the
pixel calculation still visit neighbours in order.

```python
@parallel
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

Each inner `prange` must be the only statement in its parent loop.
Use distinct indices. The start and stop of an inner loop can depend
on the outer indices. This example visits each unordered pair once.

```python
@parallel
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

Use `prange(i + 1)` to include the diagonal, as in
[covariance.py](4.Finance/covariance.py), or `prange(i + 1, n)` for the
strict upper triangle. In three dimensions the innermost bounds can use
both outer indices, as in `prange(j, i + 1, 2)`.

Dependent bounds must be affine in the outer indices. You can add or
subtract offsets and multiply an index by an independent integer.
Products of two indices such as `i * j` are unsupported. The step can
be negative and must be independent of the parallel indices. Python
evaluates independent expressions such as `len(x)` once per launch.
The host integers used in dependent bounds must fit in signed 32 bits.
Use `range` for a sequential inner loop when iterations depend on earlier
results.

With two loops and an inner step of 1 or -1 (the default), the launch
covers exactly the points of the domain. Point numbers run row by row,
and each thread finds its row from a quadratic. No thread falls outside
the triangle. When the rows times the longest row exceed 2\*\*31 - 1, as
for a triangle of more than 46,340 rows, the host splits the rows into
several consecutive launches. Other dependent domains, in three dimensions or
with another step, run on an enclosing rectangle whose extra positions
the GPU skips.

When using `arrays="copy"`, leave an output array read-write if you need
to preserve the untouched half. The covariance sample can use `Out`
because it writes both halves.

For a function containing only two nested `range` loops, `collapse=2`
selects both dimensions.

```python
@parallel(collapse=2)
def copy_image(width: int, height: int, src, dst):
    for row in range(height):
        for col in range(width):
            dst[row, col] = src[row, col]
```

- With implicit loop selection, write one outer `for i in range(n)` as the
  function body, optionally preceded by a docstring. Use integer parameters
  for the bounds. `collapse=2` requires two ordinary `range` loops.
- Import `prange` at module scope. Its bounds may be Python expressions.
  The start and step must fit in signed 32-bit integers. Use arrays for
  results that Python needs after the loop. Keep scalar assignments local
  to each iteration.
- Each parallel dimension supports up to `2**31 - 1` iterations. An empty
  range skips compilation and device work. Surrounding Python code still runs.
- Keep indices and bounds unchanged inside the loop. Parallel loops cannot
  use `break`, `continue`, `return` or `for ... else`. A sequential inner
  loop can use `break` and `continue`. Pass captured values as parameters.
  Use a fixed signature. Defaults and keyword arguments work.
- Calls finish synchronously. A function without a `return` gives `None`.
  NumPy arrays are mapped by default. To copy them, use
  `copy_saxpy = saxpy.with_options(arrays="copy")` and call
  `copy_saxpy(n, 2.0, x, y)`. Both calls reuse the same compiled kernel.
  `In` and `Out` can save transfers. Device arrays stay on the GPU in
  either mode.
- For timing, call `saxpy.prepare()` first to compile all loops. Inspect
  the generated code with `print(saxpy.source)`. To compare with the
  original Python loop, call `saxpy.__wrapped__(n, 2.0, x, y)` on host arrays.
- Optional tuning parameters `threads` and `blocks` set the block size
  and maximum block count per axis. The defaults are 128 threads in 1D,
  16 per axis in 2D, 8 per axis in 3D and up to 256 blocks per axis.
  The total block size must fit within 1024 threads. Larger ranges are
  covered by repeated strides.

## Writing your own kernel

For algorithms where threads in a block exchange data or wait for each
other, use `hybridizer.processfunction`, `compile` and `launch` directly.
[reduction.py](1.Simple/reduction.py) and
[matrix_multiply.py](3.Maths/matrix_multiply.py) use the
[`Kernel` helper](common.py) to specify block dimensions matching their
shared buffers. The [architecture guide](../docs/architecture.md) shows a
complete example of the low-level API. For a decorated function,
`hybridizer.processfunction(saxpy.lowered, target="cuda")` lets you inspect
the CUDA source without a GPU. Nested `prange` loops expose one function
through `transpose.lowered`. For successive loops, iterate over
`softmax.lowered` and pass each function to `processfunction` in turn.

### What a kernel can use

- **Thread coordinates**: `threadIdx`, `blockIdx`, `blockDim`, `gridDim`
  (`.x`, `.y`, `.z`), imported from `hybridizer`.
- **numpy arrays** of `float64`, `float32`, `int64`, `int32`, `int16`, `int8`,
  `uint32`, `uint8` and `bool`, with any number of axes (`a[i, j]`), and views
  that are not contiguous: `a[::2]`, `a.T`, `a[:, j]`, `a[::-1]`. `len(a)`
  works, and so does slicing inside the kernel (`v = a[2:10]`).
- **Scalars.** Annotate the ones you compute with: `n: int` becomes an
  `int` on the GPU, `r: float` a `double`. See the note below.
- **Typed arrays.** `a: NDArray[numpy.float64]` (from `numpy.typing`) tells
  the kernel what the array holds. Optional, and worth it in a kernel that
  spends its time computing: see the note below.
- **In and Out**, imported from `hybridizer`, say which way an array goes:
  `x: In[NDArray[numpy.float64]]`, `y: Out[NDArray[numpy.float64]]`, or a bare
  `x: In` for an array that is not typed. See the note below.
- **Python arithmetic and control flow**: `+ - * / // % **`, bitwise
  operators, comparisons (chained ones too), `and`/`or`/`not`,
  `x if c else y`, `if`/`elif`/`else`, `while`, `for ... in range(...)`,
  `break`, `continue`, tuple unpacking (`a, b = b, a`), local lists and tuples,
  `min`, `max`, `abs`, `len`, `int()`, `float()`, `bool()`, `complex`.
- **The math module**: `sqrt`, `exp`, `log`, the trigonometric and hyperbolic
  functions, `erf`, `gamma`, `floor`, `ceil`, `fmod`, `pi`, `e` and the rest,
  mapped to the GPU's functions of the same name (to the software double's on
  a Mac), also through `from math import ...`.
- **Your own functions**, called from the kernel. They become device
  functions, may return values, recurse (except on a Mac: Metal has no
  recursion), take default and keyword arguments, and may live in another
  module. Lambdas inside the kernel work too.
- **Module-level constants** such as `TILE = 16`.
- **Shared memory**: `buf = shared(numpy.float64, 256)` declares an array
  shared by the threads of a block; `syncthreads()` is the barrier.
- **Atomics**: `atomic_add(a, i, v)` adds `v` to `a[i]` indivisibly and returns
  the value it replaced, on every integer and float dtype -- except 64-bit
  ones on a Mac, refused with a `TypeError` that says so.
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
- **`In` and `Out` save copies with `arrays="copy"`.** An `In` array is
  copied to the GPU and not back; an `Out` array is not copied there, only
  back, so a cell the kernel does not write comes back as whatever the GPU's
  memory held. Mapped, the default, nothing is copied and they change
  nothing. A store into an `In` parameter (`x[i] = ...`) is refused when the
  kernel is compiled; one made by a function it hands the array to is not
  seen. `Out` on a number (`n: Out[int]`) is refused, and so is `launch`
  given a number, a tuple or a read-only array for an `Out` parameter. An
  `In` list is not read back.
- **A device array stays on the GPU between launches.**
  `d = hybridizer.device_array(x)` copies `x`'s cells to GPU memory once --
  a view such as `x[::2]` as its own cells -- and from then on `x` and `d` are
  independent, on a Mac too. Pass `d` to `launch` wherever an array goes, in
  either `arrays` mode: nothing is mapped or copied, whatever `In` or `Out`
  say, and what the kernel wrote is there for the next launch.
  When there is nothing to copy, because a kernel writes the array first,
  `hybridizer.device_empty(shape, dtype)` allocates it alone: like
  `numpy.empty`, its contents are undefined until written.
  `d.to_host()` returns a new numpy array with what it holds now,
  `d.copy_from(a)` writes it again from an array of the same shape and dtype,
  and `d.free()` releases it (so does dropping the last reference). `d` knows
  its `shape`, `dtype`, `ndim`, `nbytes`, `backend` and `device`. It is only
  usable under the backend and on the device that made it, and on CUDA only
  until the next `init()`, which makes a new context: anywhere else it is
  refused, and making it again is the fix.
- **Array indices must be integers**, as in numpy. `a[i / 2]` is refused when
  the kernel is compiled, with a message saying so; write `a[i // 2]` or
  `a[int(x)]`.
- **Shared memory sizes are literals**: `shared(numpy.float64, 256)`, not
  `shared(numpy.float64, n)`, since the GPU needs them when the kernel is
  compiled. Launch with a block size that matches.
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
  arrays. On a Mac, `print` and recursion are refused by name too.

When something is not supported, `processfunction` raises an error that names
the construct, rather than the kernel crashing on the GPU.

## Troubleshooting

Start with `python doctor.py`: it stops at the first problem and prints the
fix. The usual cases:

| Symptom | Cause and fix |
|---|---|
| `no backend could be initialised` | No GPU runtime this machine can use; the message says why for each backend, and so do `hybridizer.backends()` and `doctor.py`. Install the runtime for your GPU (see "Getting the GPU runtime"), or run on the CPU, slowly, with `HYBRIDIZER_BACKEND=python` |
| A different GPU than the one you meant | `hybridizer.devices()` lists them in the order they are tried; set `HYBRIDIZER_BACKEND` and `HYBRIDIZER_DEVICE`, or call `hybridizer.init(backend, device=)` first |
| **NVIDIA:** `nvidia-smi` not found, or no GPU reported | No NVIDIA driver, or no GPU visible. Install the driver; in Docker add `--gpus all`; in WSL install the driver on Windows |
| **NVIDIA:** `init` raises with `CUresult 100` | No CUDA device is visible to this process; check `CUDA_VISIBLE_DEVICES` |
| **NVIDIA:** `init` raises with `CUresult 999` or `3` | The driver needs a reboot after an update, or the GPU is in a bad state |
| **NVIDIA:** `unsupported toolchain`, or error `222`, at `compile` | The driver is older than the NVRTC that compiled the kernel. Update the driver to R580 or newer |
| **NVIDIA:** `compile` says NVRTC could not be loaded | Run `pip install -r requirements.txt` again, in the environment you run from |
| **NVIDIA:** `init` says the CUDA driver could not be loaded | The driver's own library (`nvcuda.dll`, `libcuda.so.1`) was not found: install the NVIDIA driver |
| `hybridizer is not installed` | `pip install -r requirements.txt`, in the virtual environment you run from |
| **AMD:** `no AMD GPU is visible to this process` | Your user is not in the `video` and `render` groups, or a container was started without `--device /dev/kfd --device /dev/dri` |
| **AMD:** `print` fails at launch with `hipErrorIllegalState` | The GPU sits on a slot without PCIe atomics, which device printf needs. Remove the `print` |
| **Mac:** `not an Apple Silicon GPU`, or Metal not found | The Metal backend needs Apple Silicon and macOS 15 or later |
| **Mac:** `TypeError: atomic_add on a 64-bit cell` | Apple GPUs have no 64-bit atomics: use a `float32` or `int32` array |
| pip tries to *build* hybridizer, and fails | There is no wheel for your platform or Python: use Windows x64, Linux x86_64 or macOS 15 arm64, with CPython 3.9 to 3.15; or install a C++ compiler |
| `not implemented: ...` or `invalid argument: ...` from `processfunction` | A construct hybridizer cannot translate. The message names it; see "Things worth knowing" |
| `launch: the kernel failed: CUDA_ERROR_LAUNCH_FAILED (CUresult 719)`, or HIP's `hipErrorLaunchFailure` | The kernel stopped on the GPU: a float index whose type was only known at run time, a value of the wrong type, or an index out of bounds in a kernel compiled without the check. Restart Python: the GPU context does not survive it. On a Mac the same mistakes raise a `RuntimeError` and the GPU stays usable |

## For AI agents

To try the samples non-interactively, from a fresh clone of this repository:

1. Create and activate a virtual environment (commands in "Quick start"), then
   run `pip install -r requirements.txt`. `hybridizer`, `numpy` and, on Linux
   and Windows, `nvidia-cuda-nvrtc` install from wheels; no compiler is
   involved.
2. Run `python doctor.py`. Exit code 0 and a last line starting with `Ready.`
   mean the machine works. Otherwise the `[FAIL]` line and the `To fix:` text
   after it say what is wrong. A missing GPU or driver cannot be fixed from
   Python: report it rather than retrying. The `[ok] backend` and `GPU` lines
   say which GPU the samples will use.
3. Run `python run_all.py`. Success is exit code 0 and `N of N samples
   passed`. Each sample prints one line, `<name> ok <details>`, or `FAILED`
   followed by its last lines of output, or `skipped` and why when the GPU
   cannot run it (the histogram on Metal: no 64-bit atomics); a skipped
   sample is not a failure.
4. Start from "Parallel loops" for independent iterations and "Writing your
   own kernel" for shared memory or barriers. Use `--source` to see the
   code generated for the GPU.

## About these samples

They live with the package they exercise, in
[hybridizer-python](https://github.com/hybridizer-io/hybridizer-python),
and `requirements.txt` pins the version published with each release. Issues
and questions are welcome there.

Hybridizer also compiles C# and .NET code to CUDA: see
[hybridizer-basic-samples](https://github.com/hybridizer-io/hybridizer-basic-samples)
and the documentation at [docs.hybridizer.io](https://docs.hybridizer.io/).

The samples are under the MIT license; see [LICENSE](../LICENSE).
