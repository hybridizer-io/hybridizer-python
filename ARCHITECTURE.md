# HybridPython

HybridPython runs ordinary Python functions on an NVIDIA GPU. You write a
kernel as a Python function, and the `hybridizer` module transcodes it to CUDA
C++, compiles it at run time for the GPU in the machine, and launches it on
numpy arrays.

```python
import numpy
import hybridizer
from hybridizer import blockDim, blockIdx, gridDim, threadIdx

def saxpy(n: int, a: float, x, y):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        y[i] = a * x[i] + y[i]
        i += blockDim.x * gridDim.x

hybridizer.init()                                  # once per process
hc = hybridizer.processfunction(saxpy)             # Python  -> CUDA source
hc = hybridizer.compile(hc)                        # CUDA -> PTX -> a module for the GPU

n = 1 << 20
x, y = numpy.random.rand(n), numpy.random.rand(n)
hybridizer.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, 2.0, x, y)
```

This document explains how that works. For how to *use* it -- what a kernel
may contain, the samples, troubleshooting -- see
[samples/README.md](samples/README.md). For installing
from PyPI, see [PYPI.md](PYPI.md).

## The idea

A CUDA kernel is statically typed C++; a Python function is not typed at all.
HybridPython does not try to infer every type. It does two things instead.

1. **It carries Python's dynamic typing onto the device.** A value whose type
   is not known when the kernel is compiled is a `hybpython::thing`: a
   24-byte cell holding a type tag and a value. Arithmetic, comparison and
   indexing on a `thing` look at the tag at run time, on the GPU, the way the
   Python interpreter would.
2. **It uses a static type wherever one is known.** An annotation (`n: int`,
   `a: float`), a literal, a thread index or the result of an operation on
   typed operands is a plain C++ `int`, `int64_t`, `double` or `bool`. An
   array annotated with its element type (`x: NDArray[numpy.float32]`) is
   read and written as that type. Those cost what they cost in hand-written
   CUDA.

Every Python operation becomes a call to a C++ template in a runtime header,
`hybpython.cuh`, instantiated with the types of its operands. The C++ compiler
then picks the implementation: a machine addition when both sides are `int`, a
tag dispatch when one side is a `thing`. The transcoder itself stays simple --
it maps syntax to templates and tracks types -- and the semantics of Python
live in one header.

So a kernel is as fast as its annotations allow, and a kernel with none still
runs.

## The pipeline

```
 Python function
      |  processfunction      inspect.getsource -> ast -> JSON -> C++ AST
      v                       -> typed expressions -> CUDA source
 hc["source"]
      |  compile, 1st half    NVRTC, with the runtime headers, for this GPU's
      v                       architecture (hybridizer.cuda.cudajitcode alone)
 hc["intermediate"]
      |  compile, 2nd half    the CUDA driver's linker
      v                       (hybridizer.cuda.ptxlinkcode alone)
 hc["binary"]
      |  launch               load the module (cached), map the arguments,
      v                       run, read errors back, unmap
 results in the numpy arrays
```

Each step takes the kernel -- a Python `dict` -- and returns it with more in
it. Nothing is hidden in the extension between calls: the dict is the whole
state of a compiled kernel.

| Key | Set by | Holds |
|---|---|---|
| `target` | `processfunction` | The GPU language the source is written in: `"cuda"`, the only one so far (`processfunction(fn, target="cuda")`) |
| `kernelname` | `processfunction` | The function's name, which is the entry point's |
| `argtypes` | `processfunction` | The C++ type of each parameter: `int`, `double`, `hybpython::thing`, or `hybpython::nparray<float>` for an array annotated with its element type |
| `source` | `processfunction` | The generated source; also under `cuda` for the CUDA target |
| `raises` | `processfunction` | One `(type, message, function, file, line)` per `raise` and `assert` |
| `boundscheck` | `compile` | Whether the kernel was compiled with index checking |
| `intermediate`, `log` | `compile` | The compiler's output (PTX) and its log; also `ptx`, `nvrtclog` under CUDA |
| `binary`, `linklog` | `compile` | The linked image and the linker's log; also `cubin`, `linkerinfo` under CUDA |

`launch` also keeps the loaded module in the dict, so a second launch of the
same kernel does not load it again.

### 1. processfunction: Python to CUDA

**Reading the source.** The function's source is read with
`inspect.getsource` and parsed by Python's own `ast` module.
[hybridizer_ast.py](hybridizer_ast.py) exports that tree as JSON,
and [hybast.cpp](hybast.cpp) rebuilds it as C++ nodes.

The detour through JSON is deliberate. The transcoder was first written
against CPython's C AST, which stopped being a public API after Python 3.7
and changes shape between versions. The C++ side now owns its node model, in
the 3.7 vocabulary, and `hybridizer_ast.py` is the one place that adapts a
newer Python's tree to it. Supporting a new Python version is a change to
that file.

**Transcoding.** Two classes share the work, in
[Transcoder](Transcoder).

- `Hybridizer` handles expressions and statements. Each expression comes back
  as a `TypedExpression`: a piece of C++ text and the type it has. It keeps
  the scopes -- which names are locals or parameters, and of what type.
- `CUDAKernelWriter` handles functions and the module. It finds what a kernel
  calls, transcodes each callee once, and assembles the source: prototypes,
  device functions, then the `__global__` entry point.

**Names.** A name is looked up as Python would: local and parameter first,
then the module the function is written in. What a module-level name is
decides what happens to it.

| The name is | It becomes |
|---|---|
| A number (`TILE = 16`) | A literal, folded in when the kernel is transcoded |
| A Python function | A device function, transcoded in its own module |
| A member of `math` | The CUDA function or constant of the same name |
| An intrinsic (see below) | The C++ name it declares |
| Anything else | A refusal that names it |

**Types.** A parameter annotated `int` or `float` is a C++ `int` or `double`;
an unannotated one is a `thing`. A local takes the type of the first value
bound to it. The result type of an operation is computed from its operands'
types, and an integer operation is 64 bits wide as soon as one operand is.
A device function's parameters and return value are `thing`.

**Typed arrays.** A parameter annotated `NDArray[numpy.float32]` -- numpy's
own spelling, from `numpy.typing` -- is an array whose element type the
kernel knows. The variable is still a `thing`, and everything but a
subscript sees one: it can be sliced, passed to a device function, handed to
`atomic_add`. A subscript of it is typed: `a[i]` reads a `float` cell and
comes out as a `double`, an integer cell comes out as a 64-bit integer, a
`bool_` cell as a `bool`, and the arithmetic around it is done on those.

The annotation is matched by name, as `int` and `float` are, so the element
type is written as numpy's name for it under whatever the module calls
numpy: `float64`, `float32`, `int64`, `int32`, `int16`, `int8`, `uint64`,
`uint32`, `uint16`, `uint8` or `bool_`. Python's `float` means `float64`;
Python's `int` is refused, because which numpy integer it means depends on
the platform. A device function's parameters can be annotated the same way,
and a buffer from `shared(numpy.float32, 256)` is typed by the dtype written
in the call.

**Device functions** become a struct with a static `call` and a `return_t`
typedef, so that a caller can name the return type before the body is seen.

**Refusals.** What the transcoder cannot express it refuses, at this step,
with a message naming the construct: `dict`, `try`/`except`, `with`,
`global`, a float used as an index. A kernel that passes `processfunction`
should not fail for a reason that was knowable from its source.

For the `saxpy` above, with a call to a helper `half()` added, the output is:

```cpp
#include <hybpython.cuh>

struct __devicefunction_0_half
{
    typedef hybpython::thing return_t ;
    static __device__ hybpython::thing call (hybpython::thing x) ;
} ;

__device__ hybpython::thing __devicefunction_0_half::call (hybpython::thing x)
{
    return hybpython::cast <return_t,hybpython::thing>::from (
        hybpython::binary_op <hybpython::binaryops::mul <hybpython::thing,double,hybpython::thing>>::eval <> ( x , 0.5 )) ;
}

extern "C"
__global__ void saxpy (int n , double a , hybpython::thing x , hybpython::thing y)
{
    typedef void return_t ;
    int i = hybpython::binary_op <hybpython::binaryops::add <int,int,int>>::eval <> ( threadIdx.x , ... );
    while (hybpython::compare_op<hybpython::compareops::lt<int , int>>::compare <int , int> ( i , n )) {
        hybpython::index_helper<hybpython::thing, int, hybpython::thing>::set(y, i, ...);
        hybpython::assign_op<hybpython::assignops::add<int, int, int>>::eval<int, int>(i, ...);
    }
}
```

`i` and `n` are `int`, so the loop test and the increment are integer
instructions. `x` and `y` are things, so `y[i] = ...` goes through
`index_helper`, which reads the array's tag. Annotated
`x: NDArray[numpy.float64]`, the same subscript is written
`index_helper<hybpython::nparray<double>, int, double>` and is a load.
`hc["source"]` holds this text for any kernel; reading it is the first thing to
do when a kernel misbehaves.

### 2. compile, first half: CUDA to PTX

The source is compiled by NVRTC, NVIDIA's run-time compiler, as C++14, with
`hybpython.cuh` supplied in memory. The target architecture is the one the
device in the machine reports, capped at what the toolkit supports.

`compile(hc, boundscheck=False)` compiles without index checking (see
[Errors](#errors-on-the-device)).

This is the slow step, because the header is template-heavy: 0.1 to 0.3
seconds for a small kernel. It is done once per kernel.

### 3. compile, second half: PTX to a module

The CUDA driver's linker turns the PTX into an image for the device. The
image is stored in the dict as bytes.

### 4. launch: running it

```
launch(hc, gridx, gridy, gridz, blockx, blocky, blockz, shared, stream, *args,
       arrays="map")
```

The grid and block sizes are CUDA's. `shared` is the dynamic shared memory in
bytes and `stream` a CUDA stream handle, both usually 0. `args` are the
kernel's arguments, in order, and their number is checked against
`argtypes`. `arrays` is the one keyword, and says how numpy arrays reach the
device (see below).

**Arguments are marshalled by what they are.**

| Python value | On the device | How it gets there |
|---|---|---|
| `int`, `float`, `bool`, numpy scalar | `int`/`double` if annotated, else a `thing` | By value |
| `numpy.ndarray` | A `thing` pointing at a descriptor: data pointer, and a byte stride and a length per axis. The same for a typed array, whose dtype is checked against its annotation first | **Mapped, by default.** The array's memory is page-locked and mapped into the device's address space for the launch. With `arrays="copy"`, copied to device memory and back |
| `list`, `tuple` | A `thing` pointing at an array of things | Copied in; a list is read back afterwards |

Mapping instead of copying means a kernel writes straight into the caller's
array. Non-contiguous arrays and views work either way: the stride is in
bytes and nothing assumes an element size. The array's dtype travels in the
type tag. Supported dtypes are `float64`, `float32`, the signed and unsigned
integers of 8 to 64 bits, and `bool`.

**`arrays="copy"`** copies each array to device memory before the kernel and
back after it. Which of the two is faster depends on how the kernel reads,
and [What it costs](#what-it-costs) has the numbers. Two things hold in
either mode:

- Arguments that are views of the same memory -- `a[::2]` and `a[1::2]`, two
  columns of a matrix -- are the same memory on the device. When copying,
  host ranges that overlap are merged and copied as one.
- What the kernel wrote is in the arrays when `launch` returns or raises.

A read-only array (`a.flags.writeable = False`) is not copied back, which is
how to say that an array is an input: the copy back is most of what an input
costs. When mapped, the flag changes nothing.

**The module is cached.** The loaded module is kept in the kernel dict and
reused while the CUDA context and the image are the same. A new `init`
or a new link invalidates it.

**After the kernel**, `launch` waits for it, reads back the error cell (see
below), unmaps the arrays, reads lists back, and only then raises whatever
the kernel raised.

## The runtime header

[hybridizer/include/hybpython.core.h](hybridizer/include/hybpython.core.h)
is the Python semantics, written once in C++. Every kernel includes
`hybpython.cuh`, which includes the target's prelude --
[hybpython.cuda.h](hybridizer/include/hybpython.cuda.h) for CUDA, the
qualifiers, thread indices, atomics, trap and printf as CUDA spells them --
and then the core. The three are shipped inside the package and handed to
NVRTC with every kernel.

- **`thing`**: a type tag and a union -- 64-bit integer, double, bool,
  complex, or a pointer to a list or a numpy descriptor. 24 bytes.
- **Operators**: `binary_op`, `compare_op`, `assign_op`, `unary_op`, each
  parameterised by the operation and the operand types. The specialisations
  for plain C++ types are the machine operation; the ones for `thing` switch
  on the tag. Python's rules are implemented here: `/` is true division,
  `//` and `%` floor toward negative infinity, integers are 64 bits.
- **Indexing**: `index_helper` for one axis, `indexn_helper` for several.
  Both end in one function that turns indices into a byte offset, which is
  where negative indices and bounds are handled.
- **numpy cells**: `np_peek` and `np_poke` read and write one cell of any
  supported dtype, by asking the tag which. `np_typed<cell>` does the same
  for a cell whose type is a template argument, which is what a typed array's
  subscript uses. All three are written from the same two lists of dtypes,
  and element types appear nowhere else, so a new dtype is one row in each.
- **Lists, tuples, slices, shared memory**: a slice of an array and a block's
  `__shared__` buffer are both presented as a one-axis array, so they need no
  indexing code of their own.

### Intrinsics

CUDA's own names reach a kernel through *intrinsics*: Python objects that
declare "this name is that C++ name". The transcoder emits the C++ name
instead of transcoding a body. [hybridizer/intrinsics.py](hybridizer/intrinsics.py) declares
the standard ones: `threadIdx`, `blockIdx`, `blockDim`, `gridDim`,
`syncthreads()`, `shared(dtype, count)` and `atomic_add(a, i, v)`. Its
`intrinsic` and `intrinsic_type` decorators declare new ones.

On the host these names do something harmless -- `threadIdx.x` reads 0 -- so
a kernel can also be called as ordinary Python.

## Errors on the device

A GPU thread cannot raise an exception. Three mechanisms stand in for it.

**`raise` and `assert`.** Each one in a kernel is given a number when the
kernel is transcoded. On the device it writes that number into a module-wide
cell, with a compare-and-swap so that the first one wins, and returns from
the function it is in. `launch` reads the cell after the kernel and raises
the Python exception: the type the kernel named if it is a builtin, with its
message, the function and the line of the source file.

**Indices.** A negative index counts from the end. An index outside its axis
writes a reserved code in the same cell and the access is skipped: nothing is
written, and a read gives zero. `launch` raises `IndexError`, naming the axis
and the kernel. The check costs about 2 % on a stencil;
`compile(hc, boundscheck=False)` removes it.

**Typed arrays.** `launch` checks each array against its parameter's
annotation before anything runs, and refuses another dtype by name. What it
cannot see -- an array of the wrong rank, or of the wrong dtype handed to an
annotated device function -- is found on the device at the first subscript,
reported through the same cell, and raised as `TypeError`. The access is
skipped, as for an index outside its axis.

This is not unwinding. The thread that raised carries on from the caller, and
the other threads finish, so arrays may hold partial results when the
exception arrives.

**Traps.** What the runtime cannot continue from still stops the kernel with
a trap: an operation on a value of the wrong type, a float used as an index
when the type was only known at run time, a rank mismatch. `launch` then
fails with `CUDA_ERROR_LAUNCH_FAILED`, and the CUDA context does not survive:
the process has to be restarted.

## What it costs

Measured on an RTX 4070 Laptop with CUDA 13.0.

| | |
|---|---|
| Fixed cost of a launch, no array | about 0.03 ms |
| Each array argument | about 1.2 ms to page-lock and map, plus about 0.15 ms per MB to release |
| Transcoding, compiling and linking a small kernel | 0.15 to 0.45 s, once |

Two consequences follow.

- **The mapping dominates short kernels.** A vector add of 67 million doubles
  runs at about 5.6 GB/s end to end, slower than numpy on the CPU, because
  almost all of the time is spent mapping memory rather than computing.
  HybridPython pays off when the kernel does real work per element.
- **A `thing` costs a tag test per operation.** Annotating the scalars a
  kernel computes with (`n: int`, `scale: float`) keeps its loops and
  arithmetic in native types, and annotating its arrays
  (`a: NDArray[numpy.float64]`) does the same for what it reads and writes.

### Typed arrays or not

An unannotated array is asked for its dtype at every subscript and answers
with a `thing`. In a kernel that spends its time computing, that is most of
what it does. Whole launches with `arrays="copy"`, on an RTX 3060 Ti with
CUDA 13.0:

| Kernel | Arrays unannotated | Arrays annotated |
|---|---|---|
| Matrix product, 1000x1000, no tiling | 29 ms | 17 ms |
| Box blur, 1920x1080, radius 12 | 28 ms | 18 ms |
| Box blur, 1920x1080, radius 3 | 9.0 ms | 7.9 ms |
| Saxpy, 16 million doubles | 53 ms | 52 ms |

The blur of radius 12 is within a few per cent of the same kernel written by
hand in CUDA. The saxpy does not change: it is the transfer that it waits
for, not the arithmetic, which is also why mapped kernels gain little.

### Mapped or copied

A mapped array is host memory, and the device reads it across the bus. What
that costs depends on where the kernel reads next. These are whole launches,
transfers included, on an RTX 3060 Ti with CUDA 13.0; the last column is
`arrays="copy"` with the inputs marked read-only.

| Kernel | Arrays | `map` | `copy` | `copy`, read-only inputs |
|---|---|---|---|---|
| Vector add, 16 million doubles | 384 MB | 39 ms | 74 ms | 52 ms |
| Box blur, 1920x1080, radius 3 | 32 MB | 5.6 ms | 8.7 ms | 7.0 ms |
| Matrix product, 1000x1000, no tiling | 23 MB | 69 ms | 26 ms | 24 ms |
| Eight random gathers per element, 4 million | 320 MB | 281 ms | 70 ms | 44 ms |

- **Map**, the default, when the kernel passes over its arrays once or stays
  near where it last read: a streaming operation, a stencil, anything that
  first loads a tile into shared memory. Nothing is copied, and that is
  cheaper than copying.
- **Copy** when it comes back to the same cells from far away or reads at
  random: a column of a large matrix, a gather, a lookup table. Every such
  read of a mapped array is a trip to the host.

A copy also needs the device to have room for the arrays, which mapping does
not.

## Where things are

Everything is in this repository: the CPython extension and the runtime
header.

| Path | What it is |
|---|---|
| `CUDAPython.cpp` | The extension module: the entry points, launch, the module cache |
| `Runtime/Backend.h` | What the extension asks of a GPU runtime; nothing else names one |
| `Runtime/Marshaller.h` | Python arguments to device parameters, and back |
| `Backends/Cuda/CudaBackend.cpp` | The CUDA backend: its dialect, the driver API and NVRTC |
| `Backends/Cuda/CudaApi.*` | The driver and NVRTC calls, declared here and loaded at run time |
| `Backends/Hip/` | The HIP backend, the same way: its dialect, the HIP runtime and hiprtc, loaded at run time |
| `Backends/Metal/MetalBackend.mm` | The Metal backend, Objective-C++, built on macOS only: buffers by GPU address in a residency set, `arrays="map"` by wrapping the host's pages, a pipeline specialized with the error cell's address |
| `Backends/Metal/MetalDialect.cpp` | Metal's dialect row, on every platform, so the Metal source can be generated (and checked against `tests/golden/metal`) anywhere; `MetalUnavailable.cpp` stands in for the backend elsewhere |
| `Transcoder/TargetDialect.h` | What the generated source spells differently per GPU language; each backend owns its row |
| `Transcoder/Hybridizer.*` | Expressions, statements, scopes and types |
| `Transcoder/CUDAKernelWriter.*` | Functions, device functions, module assembly |
| `Transcoder/HybType.*` | The transcoder's model of C++ types |
| `hybast.*`, `hybridizer_ast.py` | The Python AST, from `ast` through JSON to C++ |
| `hybridizer/__init__.py` | The package; finds the CUDA DLLs before loading the binary |
| `hybridizer/intrinsics.py` | The intrinsics a kernel imports, re-exported as `hybridizer.threadIdx`... |
| `hybridizer/cuda.py` | What only the CUDA backend has: `initcuda`, `cudajitcode`, `ptxlinkcode` |
| `hybridizer/include/` | The runtime headers: `hybpython.core.h`, shared, behind a prelude per target (`hybpython.cuda.h`, `.hip.h`, `.metal.h`); `hyb_double.metal.h` is binary64 in software for Metal |
| `samples` | Runnable samples |
| `tests` | The test scripts below |
| `setup.py`, `pyproject.toml` | The build, and the wheels for PyPI |

## Building and testing

Build the extension in place, from the root of the repository, with a C++
compiler -- no CUDA toolkit, see the README:

```
python setup.py build_ext --inplace
```

On Windows this needs an "x64 Native Tools Command Prompt for VS 2022". On
Linux, `tests/run_gpu.sh` describes a container that has everything.

| Script | Checks | Needs a GPU |
|---|---|---|
| `tests/run.sh` | The AST round trip: source to JSON to C++ nodes | No |
| `tests/gpu_endtoend.py` | Whole kernels, end to end, against numpy | Yes |
| `tests/coverage.py` | One small kernel per language construct, each recorded as working or refused | Yes |
| `tests/verify.py` | All of the above, plus the header compiled offline by `nvcc` for host and device | Yes |
| `samples/run_all.py` | The seven samples | Yes |

`coverage.py` is the reference for what the language support is: a construct
is supported when it has a case there that runs.

## Limits

- **NVIDIA only.** The back end is CUDA: NVRTC and the CUDA driver API.
- **A kernel returns nothing.** It writes into its arrays; the functions it
  calls may return values.
- **No Python objects on the device** beyond numbers, numpy arrays, lists and
  tuples: no `dict`, no strings, no user classes.
- **No exceptions inside a kernel**: `try`/`except` is refused, and `raise`
  is a report to the caller, not control flow.
- **Module-level numbers are folded in at transcode time.** Rebinding one
  after `processfunction` has no effect on the compiled kernel.
- **One thread at a time.** A CUDA context belongs to the thread that called
  `init`; `launch` holds the interpreter lock until the kernel is done.
- **Passing a lambda or a function as a launch argument** is not available
  on current Python versions. Lambdas written inside a kernel are.
