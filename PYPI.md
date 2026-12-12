# hybridizer

Write a GPU kernel as an ordinary Python function; hybridizer transcodes it to
C++, compiles it at run time for the GPU in your machine -- NVIDIA through
CUDA, AMD through HIP, Apple Silicon through Metal -- and launches it on numpy
arrays.

```python
import numpy
import hybridizer
from hybridizer import blockDim, blockIdx, gridDim, threadIdx

def vector_add(n: int, a, b, c):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        c[i] = a[i] + b[i]
        i += blockDim.x * gridDim.x

hybridizer.init()
hc = hybridizer.compile(hybridizer.processfunction(vector_add))

n = 1 << 20
a, b, c = numpy.random.rand(n), numpy.random.rand(n), numpy.zeros(n)
hybridizer.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, a, b, c)
assert numpy.allclose(c, a + b)
```

## Install

```
pip install hybridizer-python numpy
```

- **NVIDIA** (Linux, Windows): the driver, R580 or newer (the one that supports
  CUDA 13.0). Nothing else: NVRTC comes from the `nvidia-cuda-nvrtc` package,
  which pip installs alongside.
- **AMD** (Linux): the ROCm 7 runtime (`libamdhip64`, `libhiprtc`), found in
  `ROCM_PATH` or `/opt/rocm`.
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
x86_64, Windows x64 and macOS 15 arm64, CPython 3.9 to 3.14.

## Samples

Runnable, self-checking examples -- vector add, reductions, a histogram with
atomics, Mandelbrot, a blur, tiled matrix multiply, Black-Scholes -- are in
[samples](https://github.com/hybridizer-io/hybridizer-python/tree/main/samples).
To try the package on a GPU without installing anything, open
[the tour of the API in Google Colab](https://colab.research.google.com/github/hybridizer-io/hybridizer-python/blob/main/notebooks/api/api-description.ipynb),
which lends a free NVIDIA T4.

Part of [Hybridizer](https://docs.hybridizer.io/).
