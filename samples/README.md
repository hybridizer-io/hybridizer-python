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

For a comparison with multicore NumPy, try the [inventory, backtest and
terrain benchmarks](#three-loops-against-multicore-numpy). Each one checks
every output against NumPy before reporting a speedup.

## Quick start

You need Python 3.9 or newer and one of the following GPUs.

- An NVIDIA GPU with its driver on Linux or Windows
- An AMD GPU with ROCm 7 on Linux or the AMD driver and [HIPRTC](../docs/site/getting-started.md#amd-on-windows) on Windows
- An Apple Silicon GPU on macOS 15 or later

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
`24 of 24 samples passed` (on Metal, `23 of 23 samples passed, 1 skipped on
this backend`: Apple GPUs have no 64-bit atomics, which the histogram needs).

## Requirements

| | |
|---|---|
| | NVIDIA (CUDA) | AMD (HIP) | Apple (Metal) |
|---|---|---|---|
| GPU | Compute capability 7.5 or newer: Turing, Ampere, Ada, Hopper, Blackwell (GeForce RTX 20xx and later, T4, A100, L4, H100...) | Tested on Radeon RX 9060 XT (Linux) and Radeon 610M (Windows) | Apple Silicon, M1 or later |
| Runtime | NVIDIA driver **R580 or newer**, the one that supports CUDA 13.0 (`nvidia-smi` prints its version) | ROCm 7 on Linux, AMD driver and HIPRTC on Windows | Part of macOS |
| OS | Windows 10/11 x64, or Linux x86_64 with glibc 2.28 or newer (Ubuntu 20.04+, Debian 11+, RHEL/Rocky 8+). WSL2 works | Linux x86_64 or Windows 11 x64 | macOS 15 or later |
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

**AMD** (Windows)

- Install the AMD graphics driver and [HIPRTC](../docs/site/getting-started.md#amd-on-windows).
- On a machine with both NVIDIA and AMD GPUs, set
  `$env:HYBRIDIZER_BACKEND = "hip"` before running `python doctor.py`.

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
| [`1.Simple/kmeans.py`](1.Simple/kmeans.py) | Lloyd's k-means on 2 M points in one `@parallel` function: a `prange` over points with a plain loop over centroids, NumPy `bincount` updates and a convergence test between iterations, labels and centroids returned |
| [`1.Simple/reduction.py`](1.Simple/reduction.py) | Sum of 10 M values: shared memory, `syncthreads()`, one partial sum per block |
| [`1.Simple/histogram.py`](1.Simple/histogram.py) | 10 M values into 256 bins, and a total that finishes on the device: `atomic_add()` |
| [`2.Imaging/mandelbrot.py`](2.Imaging/mandelbrot.py) | Two parallel loops with `collapse=2`, a device function, complex arithmetic. Writes `mandelbrot.pgm` |
| [`2.Imaging/box_blur.py`](2.Imaging/box_blur.py) | Two nested `prange` loops over pixels, sequential `range` loops over neighbours, `min`/`max` clamping |
| [`2.Imaging/viewshed.py`](2.Imaging/viewshed.py) | One sightline per pixel. Each thread stops at the first ridge that blocks its view. Writes `viewshed.ppm` |
| [`2.Imaging/raymarch.py`](2.Imaging/raymarch.py) | Ray marching with soft shadows, one pixel per thread under `collapse=2`: `while`, `break` and `if` per pixel, device functions, `--single` through `.lowered`; timed against CPython and NumPy and checked against NumPy. Writes `raymarch.ppm` |
| [`3.Maths/matrix_multiply.py`](3.Maths/matrix_multiply.py) | Tiled matrix product in shared memory, an `n: int` parameter, arrays annotated `NDArray[numpy.float64]` |
| [`3.Maths/inventory.py`](3.Maths/inventory.py) | `collapse=2` distributes 65,536 reorder policies. Each thread tracks one stock level and its running cost for 1,024 days |
| [`3.Maths/monte_carlo_heat.py`](3.Maths/monte_carlo_heat.py) | Random walks for the heat equation, timed in serial CPython, across CPU processes with CPython and NumPy, and on the GPU |
| [`3.Maths/heat_diffusion.py`](3.Maths/heat_diffusion.py) | 2,000 stencil steps on a grid kept in GPU memory with `device_array`, against numpy arrays mapped or copied at every launch and against NumPy on the CPU; writes an animated `heat_diffusion.png` |
| [`3.Maths/bitcoin.py`](3.Maths/bitcoin.py) | Replays the search for the nonce of Bitcoin block 840,000 offline: double SHA-256 in scalars, an explicit grid-stride kernel against `@parallel` and a direct launch of its lowered kernel; the result is checked on the CPU |
| [`3.Maths/nbody.py`](3.Maths/nbody.py) | Two star clusters collide: direct-sum gravity, all n² pairs as two plain loops, the bodies kept in GPU memory with `device_array` for 400 leapfrog steps, against NumPy in bands on the CPU; `--single` runs it in FP32 on Metal; writes an animated `nbody.png` |
| [`3.Maths/sparse_cg.py`](3.Maths/sparse_cg.py) | Conjugate gradients on a sparse matrix of a million unknowns in CSR form: a `prange` over rows whose inner `range(rowptr[i], rowptr[i + 1])` reads its bounds from data and gathers `x[col[k]]`; the solver state stays in GPU memory with `device_array`, and the convergence test is ordinary Python |
| [`4.Finance/black_scholes.py`](4.Finance/black_scholes.py) | Allocate typed arrays in Python, price options with `prange`, return calls and puts and check put-call parity |
| [`4.Finance/covariance.py`](4.Finance/covariance.py) | Triangular `prange` loops compute each covariance once and fill both halves of a symmetric matrix |
| [`4.Finance/backtest.py`](4.Finance/backtest.py) | Triangular `prange` loops test 73,536 moving-average pairs on synthetic prices, with trading costs and a final sale |
| [`4.Finance/asian_monte_carlo.py`](4.Finance/asian_monte_carlo.py) | Arithmetic-average Asian call, priced with vectorized NumPy on one and on all cores, and on the GPU, using the same paths |
| [`4.Finance/scenario_cube.py`](4.Finance/scenario_cube.py) | A cube of Monte Carlo scenarios generated once in GPU memory with `device_empty`, and a book of 27 options priced on it, against numpy arrays mapped or copied at every launch and against NumPy on the CPU |
| [`4.Finance/implied_vol.py`](4.Finance/implied_vol.py) | Implied volatility of 4 M options by safeguarded Newton: a `while` loop per option with its own exit, against NumPy compacting the unconverged options at every pass, on one and on all cores |
| [`4.Finance/american_binomial.py`](4.Finance/american_binomial.py) | A book of American puts on binomial trees, one option per thread: backward induction with early exercise in a plain double loop, the tree rows in a scratch `device_empty` array, against NumPy on one and on all cores |
| [`5.Comparisons/numba_cupy.py`](5.Comparisons/numba_cupy.py) | The same Mandelbrot kernel as a Hybridizer `@parallel` loop, a Numba `@cuda.jit` kernel and `@vectorize`, a CuPy `ElementwiseKernel` and CuPy array expressions: lines of code, where each runs, timings, checked against NumPy. Numba and CuPy are optional |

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

The multicore comparisons use NumPy worker processes on shared arrays.
The heat stencil uses threads because the bands of the plate have to wait
for one another at every step. The samples try several worker counts and
keep the fastest. Pool startup and tuning are outside the timings.
Use `--cpu-workers` to choose a count, or `--cpu-threads` for the stencil.

The tables identify each machine by its GPU. Unless a section specifies a
median, the tables show the fastest of at least two runs.

| Name in the tables | GPU | CPU of that machine |
|---|---|---|
| CUDA · RTX 3060 Ti | NVIDIA GeForce RTX 3060 Ti | Ryzen 7 5800X, 16 threads |
| HIP · RX 9060 XT | AMD Radeon RX 9060 XT | the same machine |
| CUDA · RTX 4070 Laptop | NVIDIA GeForce RTX 4070 Laptop, Windows | Ryzen 9 7845HX, 24 threads |
| HIP · Radeon 610M | Integrated AMD Radeon 610M, Windows 11 | Ryzen 9 7845HX, 24 threads |
| Metal · M5 Pro | Apple M5 Pro | M5 Pro, 18 cores |

The two cards of the first machine are not connected alike. The RTX 3060 Ti is
on eight lanes of the CPU and moves 7 to 12 GB/s to and from the host; the
RX 9060 XT is in a chipset slot, two lanes wide, and moves 0.8 GB/s. Where a
timing includes large transfers, it measures that slot more than the card.

### Three loops against multicore NumPy

The GPU can run a separate Python loop for every policy, trading strategy
or pixel. Each thread keeps its own state and decides when to stop.
Try all three from the `samples` directory with just Hybridizer and NumPy.

```bash
python 3.Maths/inventory.py --benchmark
python 4.Finance/backtest.py --benchmark
python 2.Imaging/viewshed.py --benchmark
```

- **Inventory.** When should a shop reorder, and how much should it hold
  after delivery? Each of 65,536 policies sees the same 1,024 days of
  demand. NumPy updates arrays of stock levels, costs and order decisions
  every day. With `@parallel(collapse=2)` one thread keeps the stock and
  cost of one policy and writes just its final cost. The cheapest policy
  reorders at 44 units and replenishes to 284.
- **Backtest.** Compare 384 moving averages on synthetic prices.
  `for slow in prange(windows)` followed by `for fast in prange(slow)`
  launches only the 73,536 valid pairs. Each thread tracks a position
  and charges for trades over 1,024 days. NumPy builds a matrix of
  positions over days and shorter windows for each long window.
- **Visibility.** From an 85 m tower, 38,129 of 147,456 points are
  visible. A GPU thread uses `break` at the first obstruction. NumPy
  filters the list of active rays at each step. Open `viewshed.ppm` to
  see the visible terrain in green and the tower in yellow.

The table gives milliseconds per call. **Speedup** compares the default
Hybridizer call with the fastest NumPy worker count tested on the same
machine. Both return a result that Python can read immediately.

| Sample | GPU | NumPy (processes) | Default (map) | Speedup | Copy | Resident |
|---|---|---:|---:|---:|---:|---:|
| Inventory | RTX 3060 Ti | 39.108 (12) | 1.148 | **34.1×** | 0.898 | 0.746 |
| Inventory | RX 9060 XT | 37.826 (8) | 1.529 | **24.7×** | 1.598 | 0.897 |
| Inventory | Radeon 610M | 80.317 (18) | 18.529 | **4.3×** | 17.216 | 16.264 |
| Inventory | M5 Pro | 12.838 (18) | 1.588 | **8.1×** | 1.807 | 1.747 |
| Backtest | RTX 3060 Ti | 21.967 (16) | 6.943 | **3.2×** | 2.254 | 1.709 |
| Backtest | RX 9060 XT | 23.117 (16) | 7.499 | **3.1×** | 5.715 | 2.395 |
| Backtest | Radeon 610M | 43.880 (24) | 98.588 | **0.45×** | 93.995 | 92.766 |
| Backtest | M5 Pro | 9.489 (18) | 4.504 | **2.1×** | 4.600 | 4.427 |
| Visibility | RTX 3060 Ti | 36.044 (16) | 1.415 | **25.5×** | 0.741 | 0.426 |
| Visibility | RX 9060 XT | 31.359 (16) | 2.055 | **15.3×** | 2.409 | 0.542 |
| Visibility | Radeon 610M | 75.130 (18) | 11.528 | **6.5×** | 10.032 | 9.107 |
| Visibility | M5 Pro | 11.286 (18) | 3.285 | **3.4×** | 3.463 | 3.252 |

**Map** lets the GPU access NumPy arrays in host memory. **Copy** uses
`kernel.with_options(arrays="copy")` and includes copying inputs to the GPU
and results back. **Resident** uses `device_array` and measures only the
synchronous call while the arrays stay on the GPU. This last column is
useful when another GPU kernel consumes the result.

For example, the backtest reads the same moving averages for many pairs.
Copying them once per call brings the RTX 3060 Ti time from 6.943 to
2.254 ms, **9.7× faster than NumPy** with the results back on the CPU.
On the M5 Pro, all three modes take about 4.5 ms.

`--benchmark` reports the median of three series of seven calls after
warm-up, rotating the order of the GPU modes. It checks every integer
result in each mode. Timings include CPU task dispatch and exclude input
preparation (including moving averages), compilation, worker startup,
checks and file output. NumPy uses 1, 4, 8, 12 and 16 processes on the
Ryzen 7 5800X, 1, 6, 12, 18 and 24 on the Ryzen 9 7845HX, and 1, 4, 9, 13
and 18 on the M5 Pro. Each GPU run measures its own CPU baseline. Use
`--cpu-workers N` to try just one count alongside the single-process run.

On the Radeon 610M we ran the three scripts sequentially, rotating which
script ran first across three passes. Each column reports the median time
across passes. The process count is the one that produced the median NumPy
time. Speedup is the ratio of the NumPy and mapped medians. These runs
used Python 3.13, NumPy 2.5.5, HIP runtime 6.4 and `hiprtc0702.dll`.
CPU times varied across passes, particularly for the backtest (24.6 to
48.4 ms). In all three passes, the 610M was faster for inventory and
visibility, and NumPy was faster for the backtest in every memory mode.

Without flags, each script runs a quick comparison with one NumPy process.
`HYBRIDIZER_BACKEND=python` checks a smaller problem without reporting
a GPU speedup.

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

### Replaying the search for Bitcoin block 840,000

```bash
python 3.Maths/bitcoin.py --compare --seconds 10
```

The 80-byte header of block 840,000 is in the file, so nothing touches the
network. The sample counts backwards from the known nonce, 3932395645, and
tests that many candidates on the GPU, so that the last one is the winner. Each
candidate is a double SHA-256 whose first 64 bytes are compressed once on the
CPU; the 16-word message schedule lives in scalars. A thread reports a hash
with 64 leading zero bits, and the host then recomputes it with `hashlib`,
checks it against the target and against the block hash
`0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5`.

The same `check_nonce` routine runs three ways, over the same ranges and
batches, with the same grid (128 threads, at most 16,384 blocks) and copied
arrays:

- **explicit**, the default: `search`, a kernel with its own grid-stride loop
  over `blockIdx`, `blockDim`, `gridDim` and `threadIdx`, launched with
  `hybridizer.launch`.
- **parallel**: `search_parallel`, one `for offset in range(count)` under
  `@parallel(threads=128, blocks=16384)`.
- **lowered**: `search_parallel.lowered`, the grid-stride function `@parallel`
  generates, compiled and launched by hand like `search`. It separates what
  the generated code costs from what the decorator's launch costs.

`--compare` runs all three, rotating the launch order to spread out clock
variations, and prints each one's throughput and the `@parallel` difference
against the other two. `--parallel` runs only that variant. The first launches
calibrate the speed of the slowest variant, then `--seconds` (default 10)
sets how long it runs, not counting compilation and calibration; that is
also how long `run_all.py` spends on it. The sample is skipped under
`HYBRIDIZER_BACKEND=python`.

### Loops NumPy cannot write as loops

Seven samples take work whose natural form is a loop with its own control
flow per element, and compare the plain Python loop on the GPU with the best
NumPy version of the same algorithm. The machines are those of
[What the GPU is compared with](#what-the-gpu-is-compared-with). The M5 Pro's
GPU has no FP64 unit: a Python `float` there is software double, so a sample
that must stay in double is often slower on that GPU than NumPy on every
core, and the tables say so. A dash is a combination not measured yet.

#### Implied volatility: a loop that ends when each option is done

```bash
python 4.Finance/implied_vol.py
```

The sample inverts the Black-Scholes price of 4,194,304 European calls and
puts by Newton's method, with a bisection step whenever Newton would leave the
bracket known to hold the root. The prices come from known volatilities, so
the check is that every volatility comes back (largest error 4e-10) and
reprices its option. Each option takes its own number of iterations: between
2 and 11, 6.42 on average. In Python that is a `while` loop per option that
breaks when that option has converged, and under `@parallel` that loop is the
GPU code as written: each thread leaves when its own option is done.

NumPy cannot stop one element of an array early. A vectorized Newton either
runs every option to the worst case (11 / 6.42 = 1.7 times the work needed) or
keeps the unconverged options in arrays that it compacts after every pass;
the reference does the second, in one process and on all cores.

| Backend and GPU | NumPy (1 process) | NumPy (fastest) | GPU | GPU vs. fastest CPU |
|---|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | 4,230 ms | 479 ms | 82.4 ms | 5.8× |
| HIP · RX 9060 XT | – | – | – | – |
| Metal · M5 Pro | 2,039 ms | 159 ms | 900 ms | 0.2× |

#### Pricing American options on binomial trees

```bash
python 4.Finance/american_binomial.py
```

A book of 16,384 American puts, each with its own spot, strike, volatility
and maturity, is priced on Cox-Ross-Rubinstein trees of 512 steps. From the
payoffs at maturity back to the root, each node is worth the larger of holding
the option and exercising it now. Each step needs the whole of the step after
it, and the `max` at every node stops the recurrence from being vectorized
along the time axis: NumPy vectorizes across nodes and options but still loops
over the 512 steps in Python. With `@parallel` the textbook double loop over
steps and nodes is written once, and each option runs it on its own GPU
thread. A kernel cannot allocate an array whose size is only known at run
time, so each thread keeps its row of node values in a column of a scratch
array allocated with `device_empty`, which never leaves the GPU.

The prices must agree with NumPy on the same trees to 1e-9, each American put
must be worth at least its European price from the same tree, and those
European prices must approach Black-Scholes.

| Backend and GPU | NumPy (1 process) | NumPy (fastest) | GPU | GPU vs. 1 process | GPU vs. fastest CPU |
|---|---:|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | 2,896 ms | 1,711 ms | 114 ms | 25× | 15× |
| HIP · RX 9060 XT | 2,964 ms | 1,721 ms | 125 ms | 24× | 14× |
| Metal · M5 Pro | 2,993 ms | 442 ms | 527 ms | 5.7× | 0.8× |

#### Colliding two star clusters, every pair on the GPU

```bash
python 3.Maths/nbody.py --bodies 8192 --single
```

Two star clusters meet during a 400-step leapfrog run. At every step each
body sums the softened pull of every other body: two plain loops, one over
the bodies the GPU distributes and one over the bodies each sums, with no
memory besides the bodies. NumPy has to broadcast `pos[None] - pos[:, None]`
into an n x n x 3 array of differences: 1.6 GB at 8,192 bodies in double. So
the CPU reference works on bands of rows shared between threads. The
positions, velocities and accelerations are device arrays for the whole run;
only the 48 frames of `nbody.png` come back. The GPU is checked against NumPy
after 10 steps, and over the full run the momentum must not drift and the
energy must stay within 1e-3 of its start.

`--single` runs the same simulation in float32 arrays and FP32 arithmetic.
`@parallel` has no precision option, so the sample compiles each kernel's
`.lowered` loop with `processfunction(..., precision="single")` and launches
it on the grid `@parallel` would use.

| Backend and GPU | Precision | device arrays | CPU (NumPy, fastest) | vs. CPU |
|---|---|---:|---:|---:|
| CUDA · RTX 3060 Ti | double | 7,142 ms | 108,709 ms | 15× |
| HIP · RX 9060 XT | double | 6,594 ms | 143,773 ms | 22× |
| Metal · M5 Pro | double | 67,275 ms | 22,741 ms | 0.3× |
| Metal · M5 Pro | single | 2,867 ms | 20,665 ms | 7.2× |

#### Ray marching a scene, one pixel per thread

```bash
python 2.Imaging/raymarch.py --single
```

Four spheres stand on a checkered floor. Each pixel is one GPU thread that
runs `render()`, an ordinary scalar Python function: it marches a ray through
a signed distance field until the ray hits a surface or leaves the scene, then
marches a second ray toward the light for a soft shadow. The distance field
and the material it calls are small device functions; a device function
returns one scalar, so `render()` writes the pixel's colour into the image and
returns its number of steps. Rays need
different amounts of work, from 7 to 205 steps per pixel at 640 x 400 (31 on
average), and take different branches; each thread stops when its own ray is
done. NumPy cannot run `render()` on arrays, so the sample writes the
algorithm again for it: each pass advances every ray still marching by one
step, with whole-array temporaries and index bookkeeping. `render()` itself
also runs in CPython on 16 rows, scaled to the whole image.

In double the image matches NumPy to the bit; with `--single` no pixel may be
off by more than one level of the 8-bit image.

| Backend and GPU | Precision | CPython (1 thread, est.) | NumPy (1 process) | NumPy (fastest) | GPU | GPU vs. fastest CPU |
|---|---|---:|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | double | 7,947 ms | 170 ms | 44.5 ms | 33.9 ms | 1.3× |
| HIP · RX 9060 XT | double | – | – | – | – | – |
| Metal · M5 Pro | double | 3,320 ms | 101 ms | 15.4 ms | 55.8 ms | 0.3× |
| Metal · M5 Pro | single | 3,296 ms | 103 ms | 14.9 ms | 6.2 ms | 2.4× |

#### Clustering with k-means: GPU and NumPy in one function

```bash
python 1.Simple/kmeans.py
```

Lloyd's algorithm clusters 2,000,000 points in 8 dimensions into 16 clusters.
In `kmeans`, a single `@parallel` function, the assignment is a `prange` over
the points, where each point runs a plain loop over the centroids and keeps
the nearest with `if distance < best_distance`. The update between two
assignments is ordinary NumPy (`bincount`), and so is the test that stops once
no point changes cluster. The program is not split into kernels and launch
calls: the loop that does the work runs on the GPU, and the bookkeeping stays
in NumPy.

The per-point loop stores nothing per (point, centroid) pair. NumPy needs
every distance at once: an n x k matrix, 256 MB here, so the reference works
in chunks, using `|x|^2 - 2 x.c + |c|^2` whose `x.c` is a BLAS matrix product,
on threads. Labels are identical and centroids equal to the bit. This sample
shows the form of the code, not a speed-up: BLAS on the CPU is a strong
reference, the NumPy update is the same on both sides, the points cross the
bus at every iteration on a discrete card, and on the M5 Pro the assignment
runs in software FP64.

| Backend and GPU | NumPy (fastest) | GPU | GPU vs. fastest CPU |
|---|---:|---:|---:|
| CUDA · RTX 3060 Ti | 1,225 ms | 1,333 ms | 0.9× |
| HIP · RX 9060 XT | 1,179 ms | 3,320 ms | 0.4× |
| Metal · M5 Pro | 467 ms | 912 ms | 0.5× |

#### Solving a sparse system with the solver on the GPU

```bash
python 3.Maths/sparse_cg.py --copied
```

The matrix is a 3-D diffusion operator on a 100 x 100 x 100 grid, a million
unknowns, stored as three NumPy arrays in CSR form (`rowptr`, `col`, `val`),
with 4 to 18 entries per row. The matrix-vector product is written as Python
reads it: a `prange` over rows, and for each row a sequential
`for k in range(rowptr[i], rowptr[i + 1])` that adds `val[k] * x[col[k]]`.
The loop bounds and the gathered indices come from data. NumPy has no sparse
product; the CPU version uses `numpy.add.reduceat(val * x[col], rowptr[:-1])`,
which builds a 10-million-entry temporary for every product.

Conjugate gradients then run for 243 iterations to a relative residual of
1e-8. With device arrays the matrix and the vectors are copied to the GPU once
and never move; Python receives two numbers per iteration and tests
convergence in an ordinary `while` loop. The residual is recomputed on the CPU
with another product, and the CPU solver must stop within one iteration of the
GPU.

| Backend and GPU | numpy mapped | numpy copied | device arrays | CPU (NumPy) | vs. mapped | vs. copied | vs. CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | 20,748 ms | 7,207 ms | 735 ms | 2,930 ms | 28× | 9.8× | 4.0× |
| HIP · RX 9060 XT | 83,176 ms | 72,815 ms | 679 ms | 3,745 ms | 122× | 107× | 5.5× |
| Metal · M5 Pro | 1,418 ms | 5,481 ms | 899 ms | 1,130 ms | 1.6× | 6.1× | 1.3× |

#### Comparing with Numba and CuPy

```bash
python 5.Comparisons/numba_cupy.py
```

One Mandelbrot kernel, a loop whose length varies per pixel, is written five
ways. The Hybridizer version is the pair of loops as they would run on the
CPU, under `@parallel(collapse=2)`. Numba's `@cuda.jit` version finds its
pixel with `cuda.grid(2)`, checks it is inside the image, and is launched on a
grid of blocks computed by hand
([kernels](https://nvidia.github.io/numba-cuda/user/kernels.html)). Numba's
`@vectorize(target="cuda")` and CuPy's `ElementwiseKernel` hide the grid;
CuPy's body is CUDA C++ in a string
([kernels](https://docs.cupy.dev/en/stable/user_guide/kernel.html)). The line
counts are close; what differs is what the lines say.

The difference that shows is portability. The same Python runs on NVIDIA, AMD
and Apple GPUs. Numba's GPU target is CUDA, developed in NVIDIA's `numba-cuda`
package ([overview](https://numba.readthedocs.io/en/stable/cuda/overview.html)).
CuPy targets CUDA, with experimental AMD support
([install](https://docs.cupy.dev/en/stable/install.html)). Neither runs on
Apple GPUs, so on a Mac only the Hybridizer row runs. Numba and CuPy are
optional: without them their rows say "not available on this machine" and the
sample still checks Hybridizer against NumPy. They run in a child process,
because Numba refuses to work once Hybridizer has created its CUDA context in
the same process. On the RTX 3060 Ti the three compiled kernels are within
15% of each other, Numba's explicit kernel slightly ahead.

| Backend and GPU | Hybridizer `@parallel` | Numba `@cuda.jit` | Numba `@vectorize` | CuPy `ElementwiseKernel` | CuPy arrays | NumPy (CPU, 1 thread) |
|---|---:|---:|---:|---:|---:|---:|
| CUDA · RTX 3060 Ti | 3.73 ms | 3.43 ms | 5.38 ms | 3.95 ms | 120 ms | 852 ms |
| HIP · RX 9060 XT | 5.48 ms | not available | not available | not available | not available | 1,186 ms |
| Metal · M5 Pro | 11.0 ms | not available | not available | not available | not available | 411 ms |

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
