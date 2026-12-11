# hybridizer-python

Run ordinary Python functions on a GPU. You write a kernel as a Python
function; the extension transcodes it to C++, compiles it at run time for the
GPU in the machine, and launches it on numpy arrays.

```python
import numpy
import hybridizer
from hybridizer import blockDim, blockIdx, gridDim, threadIdx

def saxpy(n: int, a: float, x, y):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        y[i] = a * x[i] + y[i]
        i += blockDim.x * gridDim.x

hybridizer.init()          # optional: picks the GPU, else the first call that needs one does
hc = hybridizer.compile(hybridizer.processfunction(saxpy))

n = 1 << 20
x, y = numpy.random.rand(n), numpy.random.rand(n)
hybridizer.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, 2.0, x, y)
```

Install it with `pip install hybridizer-python` (the name `hybridizer` on PyPI
belongs to an unrelated project); import it as `hybridizer`.

Three backends: CUDA (NVIDIA, Linux and Windows), HIP (AMD, Linux with
ROCm 7) and Metal (Apple Silicon, macOS 15 or later). One wheel serves every
backend -- it loads the GPU's runtime the first time it needs one -- and
`hybridizer.backends()` says which backends this machine can use and why not
the others. The backend is chosen for you: the first usable of CUDA, HIP and
Metal, and its GPU with the most memory; `hybridizer.devices()` lists every
GPU in that order, and `init("hip", device=1)`, or `HYBRIDIZER_BACKEND` and
`HYBRIDIZER_DEVICE`, choose another. A kernel transcoded for one backend is
transcoded again when it is compiled or launched under another. What only CUDA has -- the PTX itself, `initcuda`'s status code --
is in `hybridizer.cuda`.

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

Apple GPUs have no double, so on Metal a float is `hyb_double`, IEEE-754
binary64 done in integer arithmetic: the results are Python's, bit for bit,
and arithmetic-bound kernels pay for it (memory-bound ones barely notice).
Every function of `math` that the other backends map has a software
version: fdlibm's, within 1 ulp (2 for the hyperbolic ones), and CPython's own
for `remainder` (exact), `gamma` and `lgamma`. What Metal refuses, by name:
`print`, recursion, and an atomic add on a 64-bit cell (float64, int64).

## Where to read next

- [notebooks/api/api-description.ipynb](notebooks/api/api-description.ipynb)
  -- a guided tour of the API, to run cell by cell; the other notebooks walk
  through the Python language reference, intrinsics and marshalling.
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
missing, and the python backend runs kernels. To run kernels you need the driver and NVRTC (`pip install
"nvidia-cuda-nvrtc==13.0.*"`, or a CUDA toolkit).

## Testing

| Command | Needs |
|---|---|
| `./tests/native/ast_roundtrip.sh [python]` | A Python with its headers. No CUDA, no GPU. |
| `python tests/verify.py --skip-gpu` | A CUDA toolkit |
| `python tests/verify.py` | A CUDA toolkit and an NVIDIA GPU |
| `python samples/run_all.py` | A GPU, or `HYBRIDIZER_BACKEND=python` |
| `python tests/python/python_backend.py` | The built extension; no GPU |
| `HYBRIDIZER_BACKEND=python python tests/gpu/coverage.py` (and `gpu_endtoend.py`, `auto_backend.py`) | The built extension; no GPU |
| `python tests/source/golden_dump.py --check` | The built extension, on any system; nothing is compiled or launched |
| `python tests/source/metal_compile.py` | Xcode's Metal toolchain; compiles the recorded Metal kernels as MSL 3.2 (macOS 15), runs nothing |
| `python tests/source/ptx_equiv.py --out a.json` | A CUDA toolkit and an NVIDIA GPU |

`golden_dump.py` compares the source generated for every kernel of the tests
and samples, for each target (CUDA, HIP, Metal), with `tests/source/golden`. A change that is meant to alter the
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
