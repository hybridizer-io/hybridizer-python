# hybridizer

Distribute independent iterations of a Python loop across an NVIDIA, AMD
or Apple GPU. Save the example in a Python file so Hybridizer can read
the function's source.

```python
import numpy
from hybridizer import parallel

@parallel
def vector_add(n: int, a, b, c):
    for i in range(n):
        c[i] = a[i] + b[i]

n = 1 << 20
a, b, c = numpy.random.rand(n), numpy.random.rand(n), numpy.zeros(n)
vector_add(n, a, b, c)
assert numpy.allclose(c, a + b)
```

The first non-empty call compiles the loop for the selected GPU.
To run Python code between parallel loops, import `prange` from
`hybridizer` and mark each loop with `for i in prange(n)` inside an
`@parallel` function. Nest two or three `prange` loops directly to
distribute a rectangular or triangular grid in a single launch. For
example, `for j in prange(i + 1)` visits columns 0 through `i` of row
`i`. Python resumes once the computation finishes.
For algorithms that need shared memory or thread barriers, use the
explicit kernel API.

## Install

```
pip install hybridizer-python numpy
```

- **NVIDIA** (Linux, Windows): the driver, R580 or newer (the one that supports
  CUDA 13.0). Nothing else: NVRTC comes from the `nvidia-cuda-nvrtc` package,
  which pip installs alongside.
- **AMD** (Linux): the ROCm 7 runtime (`libamdhip64`, `libhiprtc`), found in
  `ROCM_PATH` or `/opt/rocm`.
- **AMD** (Windows x64) needs the AMD display driver's HIP runtime and HIPRTC
  from the HIP SDK or [AMD's Windows rocm-sdk-core wheel](https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/).
- **Apple Silicon** (macOS 15 or later): nothing; Metal is part of the
  system. A float is binary64 in software there (Apple GPUs have none), with
  Python's results bit for bit, and every function of `math`; `print`,
  recursion and 64-bit atomics are refused by name.

The first call that needs a GPU picks one: the first usable of CUDA, HIP and
Metal, and its GPU with the most memory. `hybridizer.init("hip", device=1)`,
or `HYBRIDIZER_BACKEND` and `HYBRIDIZER_DEVICE`, choose another;
`hybridizer.devices()` lists them and `hybridizer.backends()` says why a
backend cannot be used. Without a
GPU the package still imports and transcodes, and `hybridizer.init("python")`
runs kernels on the CPU: the kernel's Python, once per GPU thread, in the
interpreter -- hundreds of times slower, never chosen for you, and a way to
step through a kernel with pdb. Wheels are published for Linux
x86_64, Windows x64 and macOS 15 arm64, CPython 3.9 to 3.15.

## Samples

Runnable, self-checking examples -- vector add, reductions, a histogram with
atomics, Mandelbrot, a blur, tiled matrix multiply, Black-Scholes -- are in
[samples](https://github.com/hybridizer-io/hybridizer-python/tree/main/samples).
To try the package on a GPU without installing anything, open
[the tour of the API in Google Colab](https://colab.research.google.com/github/hybridizer-io/hybridizer-python/blob/main/notebooks/api/api-description.ipynb),
which lends a free NVIDIA T4.

Part of [Hybridizer](https://docs.hybridizer.io/).
