# hybridcuda

Write a GPU kernel as an ordinary Python function; hybridcuda transcodes it to
CUDA, compiles it with NVRTC for the GPU in your machine, and launches it on
numpy arrays.

```python
import numpy
import hybridcuda
from hybcuda import blockDim, blockIdx, gridDim, threadIdx

def vector_add(n: int, a, b, c):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        c[i] = a[i] + b[i]
        i += blockDim.x * gridDim.x

hybridcuda.initcuda()
hc = hybridcuda.ptxlinkcode(hybridcuda.cudajitcode(hybridcuda.processfunction(vector_add)))

n = 1 << 20
a, b, c = numpy.random.rand(n), numpy.random.rand(n), numpy.zeros(n)
hybridcuda.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, a, b, c)
assert numpy.allclose(c, a + b)
```

## Install

```
pip install hybridcuda numpy
```

You need an NVIDIA GPU and its driver (R580 or newer, the driver that supports
CUDA 13.0). Nothing else: NVRTC comes from the `nvidia-cuda-nvrtc` package,
which pip installs alongside. Wheels are published for Windows x64 and Linux
x86_64, CPython 3.9 to 3.14.

## Samples

Runnable, self-checking examples -- vector add, reductions, a histogram with
atomics, Mandelbrot, a blur, tiled matrix multiply, Black-Scholes -- are in
[samples](https://github.com/hybridizer-io/hybridizer-python-gpu/tree/main/samples).

Part of [Hybridizer](https://docs.hybridizer.io/).
