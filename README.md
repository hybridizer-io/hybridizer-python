# hybridizer-python

Run independent iterations of a Python loop on a GPU. Save this example in
a Python file so Hybridizer can read its source.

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

`@parallel` distributes the outer `range(n)` across the selected GPU.
The first non-empty call compiles the loop. Later calls reuse it, even
when `n` changes. Use `@hybridizer.parallel(collapse=2)` for two
independent nested `range` loops.

To mix Python and GPU work in the same function, mark each parallel loop
with `hybridizer.prange`. Each parallel computation finishes before Python continues.
Here NumPy sums the weights before the second loop normalizes them.

```python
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

numpy.testing.assert_allclose(normalize(x), x**2 / numpy.sum(x**2))
```

Two or three directly nested `prange` loops run in a single GPU launch.
[Box blur](samples/2.Imaging/box_blur.py) visits a rectangular image.
[Covariance](samples/4.Finance/covariance.py) uses `prange(i + 1)` to
visit the lower triangle of a symmetric matrix, including its diagonal.

[The samples](samples/README.md#parallel-loops) cover loop restrictions,
array transfers, and when to use the explicit kernel API.
See [how GPU loops compare with multicore NumPy](#when-a-gpu-loop-beats-multicore-numpy)
on inventory planning, strategy backtesting and terrain visibility.

Install it with `pip install hybridizer-python` (the name `hybridizer` on PyPI
belongs to an unrelated project); import it as `hybridizer`.

To try it on a GPU without installing anything, open a notebook in Google
Colab, which lends a free NVIDIA T4: the tour of the API
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hybridizer-io/hybridizer-python/blob/main/notebooks/api/api-description.ipynb)
or the Mandelbrot sample
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hybridizer-io/hybridizer-python/blob/main/notebooks/samples/mandelbrot.ipynb).
The first cell of each notebook installs the package there.

Three GPU backends run on supported hardware. CUDA (NVIDIA) and HIP (AMD)
run on Linux and Windows, and Metal runs on Apple Silicon with macOS 15
or later. One wheel serves every
backend -- it loads the GPU's runtime the first time it needs one -- and
`hybridizer.backends()` says which backends this machine can use and why not
the others. The backend is chosen for you: the first usable of CUDA, HIP and
Metal, and its GPU with the most memory; `hybridizer.devices()` lists every
GPU in that order, and `init("hip", device=1)`, or `HYBRIDIZER_BACKEND` and
`HYBRIDIZER_DEVICE`, choose another. A kernel transcoded for one backend is
transcoded again when it is compiled or launched under another. What only CUDA has -- the PTX itself, `initcuda`'s status code --
is in `hybridizer.cuda`.

On Windows, HIP needs the AMD display driver's runtime and the HIPRTC
compiler. See [AMD setup](docs/site/getting-started.md#amd-on-windows)
for the tested compiler wheel and instructions for selecting a Radeon on a
machine that also has an NVIDIA GPU.

A fourth backend, `python`, runs a kernel with no GPU at all:
`hybridizer.init("python")`, or `HYBRIDIZER_BACKEND=python`, calls the
kernel's own Python function once per GPU thread, in the interpreter, with
thread indices, barriers, shared memory and atomics behaving as they do on a
device. It is hundreds of times slower, and never chosen for you. It is for a
machine without a GPU and for stepping through a kernel with pdb, one GPU
thread at a time; it still transcodes each kernel, so what runs there is what
a GPU would take, and it checks the algorithm and its threading, not the
generated code. Its settings (strictness, the order the threads run in) are
in `hybridizer.python`, and [docs/architecture.md](docs/architecture.md#the-python-backend)
shows how to debug a kernel with it.

Metal uses software FP64 (`hyb_double`) for Python floating-point arithmetic
by default. The FP64 implementations of `math` use fdlibm (within 1 ulp,
2 for the hyperbolic functions) and CPython's algorithms for `remainder`,
`gamma` and `lgamma`. Metal refuses `print`, recursion and atomic addition on
64-bit cells.

For a kernel that can tolerate single-precision rounding, select
native FP32 when transcoding it. The decorated function exposes its
grid-stride loop as `saxpy.lowered` for the low-level API.

```python
hc = hybridizer.compile(hybridizer.processfunction(saxpy.lowered, target="metal", precision="single"))
x, y = x.astype(numpy.float32), y.astype(numpy.float32)
hybridizer.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, 2.0, x, y)
```

The choice applies to Python float arguments, literals, intermediate results
and device functions called by this kernel. For example, an accumulator
starting at `0.0` rounds to FP32 after each addition. A single-precision
kernel accepts float32 and integer or boolean arrays. Convert float64 arrays
explicitly before launch or before creating a device array. The compiler's
fast-math setting is independent of this option. On Metal, `math.erf`,
`math.erfc`, `math.gamma` and `math.lgamma` use the existing software
routines internally and return FP32 results. The remainder functions and
`math.hypot` also use software for selected very small operands. Use `precision="double"` to
request the default explicitly.

`precision` is accepted on every backend, so a program can pass it whatever
GPU it lands on. `None` and `"double"` give what no `precision` gives, the
same source to the byte. Only Metal implements `"single"` so far: elsewhere
(CUDA, HIP, the python backend) it warns with `hybridizer.PrecisionWarning`,
a `UserWarning` naming the backend, and the kernel runs in double precision.
Without `target`, that is the backend in use. A kernel transcoded in single
precision for Metal and then compiled or launched under CUDA or HIP is
transcoded again for that backend, as any kernel written for another backend
is, in double and with the same warning; the python backend runs its function
with Python's floats, with the warning. To make it an error:
`warnings.simplefilter("error", hybridizer.PrecisionWarning)`.

Single precision changes more than an accumulator's rounding, and none of
the following warns. Measured on an Apple M5 Pro; each is right in double:

- An integer that passes through a float is exact only up to 2\*\*24:
  `int(n * 1.0)` with `n = 50000001` gives 50000000, and an int64 cell
  holding 16777217, multiplied by `1.0` and stored back, becomes 16777216.
  That covers an index computed through a float, and integer data touched
  by float arithmetic.
- A uniform draw can reach 1.0: `4294967295 / 4294967296.0 < 1.0` is false,
  so `log(1 - u)` in a Monte Carlo kernel can be the log of zero.
- A float argument or literal beyond float32's range, about 3.4e38, becomes
  infinity: `x * 1e-10` with `x = 1e39` gives `inf`, where double gives 1e29.
- Subnormals, below about 1.2e-38, are flushed to zero by subtraction and
  comparison: `1e-40 == 2e-40` is true, and the difference between the two
  smallest normal floats is 0.
- `math.isclose`'s default tolerance, 1e-09 relative, is below float32's
  resolution (2\*\*-24, about 6e-8), so it holds only for equal values, and
  for subnormals, flushed as above. Ten additions of 0.1 give 1.0000001,
  which `isclose(s, 1.0)` rejects; double's 0.9999999999999999 passes. A
  kernel cannot pass `rel_tol`: write the test out, as
  `abs(a - b) <= 1e-6 * max(abs(a), abs(b))`.

To reproduce the 3×3 box blur comparison on an Apple GPU, run
`PYTHONPATH=src python tests/gpu/metal_blur.py` after building the extension.

## When a GPU loop beats multicore NumPy

The inventory sample tests 65,536 ways to reorder stock. Tomorrow's stock
depends on today's sales, so each policy must process 1,024 days in order.
NumPy updates whole arrays every day.
With `@parallel(collapse=2)`, each GPU thread tracks one policy and writes
just its final cost. On an RTX 3060 Ti that took **1.15 ms** per call,
compared with **39.11 ms** for NumPy on a Ryzen 7 5800X.

These speedups compare the default call on NumPy arrays with the fastest
NumPy process count tested on the same machine. They include host access
to the results and exclude compilation and input preparation.

| Sample | NVIDIA RTX 3060 Ti | AMD RX 9060 XT | AMD Radeon 610M | Apple M5 Pro |
|---|---:|---:|---:|---:|
| [Inventory planning](samples/3.Maths/inventory.py) | **34.1×** | **24.7×** | **4.3×** | **8.1×** |
| [Moving-average backtest](samples/4.Finance/backtest.py) | 3.2× | 3.1× | 0.45× | 2.1× |
| [Terrain visibility](samples/2.Imaging/viewshed.py) | 25.5× | 15.3× | 6.5× | 3.4× |

On the integrated Radeon 610M under Windows, inventory and visibility
ran faster on HIP. For the backtest, NumPy on the Ryzen 9 7845HX took
about half the time of the GPU.

```bash
python samples/3.Maths/inventory.py --benchmark
```

See [timings and commands for all three samples](samples/README.md#three-loops-against-multicore-numpy)
to compare the default call, explicit copies and data kept on the GPU.

## Where to read next

- [notebooks/api/api-description.ipynb](notebooks/api/api-description.ipynb)
  -- a guided tour of the API, to run cell by cell; the other notebooks walk
  through the Python language reference, intrinsics and marshalling.
- [docs/site](docs/site) -- the user documentation, published on
  [docs.hybridizer.io/python](https://docs.hybridizer.io/python/overview) at each release.
- [docs/architecture.md](docs/architecture.md) -- how a Python function becomes a
  kernel: the pipeline, typing, marshalling, errors on the device, costs.
- [samples/README.md](samples/README.md) -- runnable, self-checking samples,
  and what a kernel may contain.
- [PYPI.md](PYPI.md) -- the package description for PyPI.
- [CONTRIBUTING.md](CONTRIBUTING.md) -- how to build, test and propose a
  change; [SECURITY.md](SECURITY.md) -- how to report a vulnerability.

## Building

With a C++ compiler, from the root of the repository:

```
python setup.py build_ext --inplace
```

The Python sources are under `src/`, and the binary is built into
`src/hybridizer`: put `src` on `PYTHONPATH` to import the package from the
checkout. `tests/verify.py`, `tests/source/golden_dump.py`,
`tests/gpu/auto_backend.py` and the samples find it there themselves; the
other GPU tests want `PYTHONPATH=src`.

No CUDA toolkit is needed, on any system: the extension loads the NVIDIA
driver and NVRTC the first time it needs them. On macOS it links the Metal
framework, and needs Xcode's macOS 15 SDK or later. Without them, `import
hybridizer` and `processfunction` still work, `init` says what is
missing, and the python backend runs kernels. To run CUDA kernels you need the driver and NVRTC (`pip install
"nvidia-cuda-nvrtc==13.0.*"`, or a CUDA toolkit).

## Testing

| Command | Needs |
|---|---|
| `./tests/native/ast_roundtrip.sh [python]` | A Python with its headers. No CUDA, no GPU. |
| `python tests/verify.py --skip-gpu` | A CUDA toolkit |
| `python tests/verify.py` | A CUDA toolkit and an NVIDIA GPU |
| `HYBRIDIZER_BACKEND=hip python tests/gpu/gpu_endtoend.py` (and `coverage.py`) | The built extension on `PYTHONPATH`, an AMD GPU, the HIP runtime and HIPRTC |
| `python samples/run_all.py` | A GPU, or `HYBRIDIZER_BACKEND=python` |
| `PYTHONPATH=src python tests/python/parallel.py` | The built extension. Defaults to the Python backend, or set `HYBRIDIZER_BACKEND` to test a GPU |
| `python tests/docs/docs_check.py` | The built extension and a GPU, or `HYBRIDIZER_BACKEND=python`; checks the pages of `docs/site` and runs their complete examples |
| `python tests/python/python_backend.py` | The built extension; no GPU |
| `HYBRIDIZER_BACKEND=python python tests/gpu/coverage.py` (and `gpu_endtoend.py`, `auto_backend.py`) | The built extension; no GPU |
| `python tests/gpu/reserved_names.py [--all-names]` | The built extension; a GPU or `HYBRIDIZER_BACKEND=python` to run the kernels. `--all-names` tries every reserved name on the device |
| `python tests/source/golden_dump.py --check` | The built extension, on any system; nothing is compiled or launched |
| `python tests/source/metal_compile.py` | Xcode's Metal toolchain; compiles the recorded Metal kernels, both precisions, as MSL 3.2 (macOS 15), runs nothing |
| `python tests/gpu/metal_precision.py` | Metal; `precision="single"`, run by hand (no CI runner has Metal). Elsewhere it says so and exits 0 |
| `python tests/gpu/metal_blur.py` | Metal; a benchmark, FP64 against FP32 on the 3×3 box blur |
| `python tests/source/ptx_equiv.py --out a.json` | A CUDA toolkit and an NVIDIA GPU |

`golden_dump.py` compares the source generated for every kernel of the tests
and samples, for each target (CUDA, HIP, Metal, and Metal with
`precision="single"` in `golden/metal-single`), with `tests/source/golden`. A change that is meant to alter the
generated code rewrites those files in the same commit (`python
tests/source/golden_dump.py`), and their diff is the review of what changed.
`ptx_equiv.py` fingerprints the PTX of the same kernels, to compare two trees
on one machine when the runtime header changes.

`tests/gpu/coverage.py` is the reference for what the language support is: a
construct is supported when it has a case there that runs.

## License

MIT, see [LICENSE](LICENSE). Third-party notices are in [NOTICE](NOTICE):
`third_party/nlohmann/json.hpp` is nlohmann/json 3.7.0, also MIT, and `hyb_double` follows
Berkeley SoftFloat 3 and fdlibm.
