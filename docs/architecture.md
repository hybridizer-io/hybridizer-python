# Architecture

hybridizer runs ordinary Python functions on a GPU. You write a kernel as a
Python function; the extension transcodes it to C++ for the GPU's language,
compiles it at run time for the GPU in the machine, and launches it on numpy
arrays. Three backends share everything but the last few hundred lines: CUDA
(NVIDIA), HIP (AMD) and Metal (Apple Silicon). A fourth, `python`, runs the
kernel's own Python in the interpreter, one GPU thread at a time, for a
machine with no GPU and for debugging (see [The python backend](#the-python-backend)).

```python
import numpy
import hybridizer
from hybridizer import blockDim, blockIdx, gridDim, threadIdx

def saxpy(n: int, a: float, x, y):
    i = threadIdx.x + blockIdx.x * blockDim.x
    while i < n:
        y[i] = a * x[i] + y[i]
        i += blockDim.x * gridDim.x

hybridizer.init()                                  # optional: the first usable backend
hc = hybridizer.processfunction(saxpy)             # Python -> source for that backend
hc = hybridizer.compile(hc)                        # source -> a module for the GPU

n = 1 << 20
x, y = numpy.random.rand(n), numpy.random.rand(n)
hybridizer.launch(hc, 128, 1, 1, 256, 1, 1, 0, 0, n, 2.0, x, y)
```

This document explains how that works. For how to *use* it -- what a kernel
may contain, the samples, troubleshooting -- see
[samples/README.md](../samples/README.md). For installing from PyPI, see
[PYPI.md](../PYPI.md).

## The idea

A GPU kernel is statically typed C++; a Python function is not typed at all.
hybridizer does not try to infer every type. It does two things instead.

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
   GPU code.

Every Python operation becomes a call to a C++ template in a runtime header,
`hybpython.cuh`, instantiated with the types of its operands. The C++ compiler
then picks the implementation: a machine addition when both sides are `int`, a
tag dispatch when one side is a `thing`. The transcoder itself stays simple --
it maps syntax to templates and tracks types -- and the semantics of Python
live in one header, the same for the three backends.

So a kernel is as fast as its annotations allow, and a kernel with none still
runs.

## Parallel loops

[`@parallel`](../src/hybridizer/_parallel.py) runs the same pipeline as the
explicit example above. It reads a function's source, checks the shape of
its outer loop, and replaces that loop in the Python AST with a grid-stride
loop. With `collapse=2` it does this twice. The inner index runs along x,
so adjacent threads visit adjacent columns of a C-contiguous array. All
other loops stay sequential. Independence is a promise from the caller.
Hybridizer cannot detect overlapping writes through array views.

With [`prange`](../src/hybridizer/_prange.py), the decorator groups up to
three directly nested loops into one kernel. The innermost parallel index
runs along x, the next along y and the outermost of three along z. Each
axis has its own grid stride. A stepped range maps an iteration number
`k` to `start + k * step`. The body sees the original indices.

The host evaluates independent ranges from the outside in, stopping at
the first empty range. Inner starts and stops may be affine expressions
of the enclosing indices. For example, `prange(i + 1)` gives row `i`
the columns from zero through `i`. The step must stay independent of the
parallel indices.

A 2D nest whose inner step is 1 or -1 launches one thread per point.
Row `r` of the nonempty rows then holds `A + B * r` points, an affine
length, so the points before it number `S(r) = A * r + B * r * (r - 1) / 2`.
The host computes `A`, `B` and the nonempty rows. The kernel runs a
single axis over the point numbers `k`. Two runtime functions,
`triangle_row` and `triangle_offset` in `hybpython.core.h`, recover the
row and column. The row comes from a float square root, then integer
steps make `S(row) <= k < S(row + 1)` exact. Float and 32-bit integers are
native on every target, whereas double is emulated on Metal and slow on
consumer cards. So each launch keeps its number of rows times its longest
row below 2\*\*31, and a larger domain runs as consecutive launches of
whole rows. No list of coordinates is needed.

Other dependent ranges, in 3D or with a different step, use a rectangular
grid sized from the extremes of the enclosing ranges. This takes at most
four corners per axis in 3D. A thread reconstructs its indices and checks
the exact bounds before executing the loop body. The grid may include
unused positions, especially when the outer indices are correlated, and
the whole domain runs in one launch.

The decorator replaces each separate loop or group of nested loops with
a synchronous call, preserving Python branches, enclosing loops and
returns. Each call passes only the parameters and locals its kernel needs.

For a single kernel, `f.lowered` is the transformed function. For several
it is a tuple of functions in source order. Each has a source entry for
`inspect.getsource` and retains the array annotations the transcoder reads.
The original function remains available as `f.__wrapped__`. The decorated
call binds arguments and defaults against that original signature, computes
the grid from the loop bounds, and passes the arguments positionally to
`launch`. An empty range skips both compilation and execution.

Each kernel compiles on its first non-empty execution. A branch that is
skipped costs no compilation. `f.prepare()` compiles all kernels without
running host code. `f.source` displays the generated sources in order.
`f.with_options(arrays="copy")` shares the compiled kernels and changes
only the transfer policy. See the
[sample guide](../samples/README.md#parallel-loops) for usage and limits.

## The pipeline

```
 Python function
      |  processfunction      inspect.getsource -> ast -> JSON -> C++ AST
      v                       -> typed expressions -> source in the target's dialect
 hc["source"]
      |  compile, 1st half    the backend's compiler, with the runtime headers:
      v                       NVRTC -> PTX, hiprtc -> code object, Metal -> checked source
 hc["intermediate"]
      |  compile, 2nd half    CUDA: the driver's linker -> cubin;
      v                       HIP and Metal: the intermediate as it is
 hc["binary"]
      |  launch               load the module (cached), marshal the arguments,
      v                       run, read errors back, release
 results in the numpy arrays
```

Each step takes the kernel -- a Python `dict` -- and returns it with more in
it. Nothing is hidden in the extension between calls: the dict is the whole
state of a compiled kernel.

| Key | Set by | Holds |
|---|---|---|
| `target` | `processfunction` | The backend the source is written for: `"cuda"`, `"hip"` or `"metal"`; by default the active backend's (`processfunction(fn, target="metal")` writes for another), and CUDA's under the python backend. `"python"` for a kernel the transcoder refused and the python backend kept, which has no source |
| `kernelname` | `processfunction` | The function's Python name, which every message shows, and the entry point's unless `entrypoint` says otherwise |
| `entrypoint` | `processfunction` | Only when the function's name is one the target reserves (see [Names](#1-processfunction-python-to-gpu-source)): the generated entry point's, `__hyb_<name>`, which `launch` looks up. A dict without it -- every other kernel, and one from before the key existed -- is launched by `kernelname` |
| `argtypes` | `processfunction` | The C++ type of each parameter: `int`, `double`, `hybpython::thing`, or `hybpython::nparray<float>` for an array annotated with its element type |
| `argdirections` | `processfunction` | Which way each parameter goes, from `In` or `Out` on its annotation: `"in"`, `"out"`, or `"inout"` for neither; what `launch(..., arrays="copy")` reads to skip a copy |
| `source` | `processfunction` | The generated source; also under `cuda` for the CUDA target |
| `raises` | `processfunction` | One `(type, message, function, file, line)` per `raise` and `assert` |
| `function` | `processfunction` | The Python function, which a kernel is transcoded again from for another backend, and which the python backend runs |
| `refused` | `processfunction`, python backend | Only in a kernel of target `"python"`: the transcoder's refusal |
| `precision`, `argnames` | `processfunction` | Only in a Metal kernel transcoded with `precision="single"`: `"single"`, and the parameters' names, for the launcher's dtype refusals |
| `boundscheck` | `compile` | Whether the kernel was compiled with index checking |
| `intermediate`, `log` | `compile` | The compiler's output and its log: PTX (also `ptx`, `nvrtclog` under CUDA), a code object for HIP, the source with its headers inlined for Metal |
| `binary`, `linklog` | `compile` | The loadable image and the linker's log; also `cubin`, `linkerinfo` under CUDA |

`launch` also keeps the loaded module in the dict, so a second launch of the
same kernel does not load it again.

### Backends

The extension asks one interface, [native/runtime/Backend.h](../native/runtime/Backend.h), for
everything a GPU does: compile, link, load, allocate, copy, map host memory,
launch, wait, read the error cell. Nothing outside `native/backends/` names a vendor
(see [Layers](#layers), which CI checks).
`init(backend=None, device=None)` picks one -- the argument, else
`HYBRIDIZER_BACKEND`, else the first usable of CUDA, HIP and Metal, in that
order of maturity, and never `python`, which has to be named -- and one of
its GPUs: the argument, else
`HYBRIDIZER_DEVICE`, else the one with the most memory, the next being tried
if a context cannot be made on it. Calling it is optional: `processfunction`,
`compile` and `launch` make the same choice the first time they need a
backend (`processfunction` falls back to writing CUDA when no GPU can be used,
since transcoding needs none). `backends()` says for each backend why it can
or cannot be used, and `devices()` lists every GPU the usable ones see, in
the order they are tried, marking the one in use.

A kernel dict keeps the function it was transcoded from. Compiled or
launched under another backend than its target -- after an `init` that chose
another, or when it was written with `target=` -- it is transcoded again for
the backend in use, in place, and compiled again if it had been. A loaded
module remembers the backend that loaded it: two backends' context ids can be
equal, and a module is only ever used, and unloaded, by its own.

| Backend | Compiler | Runtime | Loaded | Where |
|---|---|---|---|---|
| `cuda` | NVRTC (`nvidia-cuda-nvrtc` from pip, or a toolkit) | the CUDA driver API | at run time, `dlopen` / `LoadLibraryEx` | Linux, Windows |
| `hip` | hiprtc, for the GPU's `--offload-arch` | the HIP runtime | at run time, `dlopen` or `LoadLibraryEx` | Linux with ROCm 7, Windows x64 with the AMD driver and HIPRTC |
| `metal` | the system's Metal compiler, MSL 3.2 | Metal, Objective-C++ | linked: Metal is part of macOS | macOS 15, Apple7 GPUs (M1 and later) |
| `python` | none: the kernel's Python runs as it is, after the CUDA transcoder has checked it | the interpreter (`src/hybridizer/_interpreter.py`) | nothing to load | anywhere the package imports |

No toolkit is needed to build the extension, and `import hybridizer` and
`processfunction` work on any machine: a backend's libraries are looked for
the first time it is initialised, and their absence is the answer
`backends()` gives. Each backend also owns its *dialect*, the row of
[native/core/TargetDialect.h](../native/core/TargetDialect.h) that says how its
language spells an entry point, a device function, shared memory, a float
literal, and what it refuses by name. HIP's row is CUDA's spellings under
HIP's name; Metal's differs in almost every field.

### 1. processfunction: Python to GPU source

**Reading the source.** The function's source is read with
`inspect.getsource` and parsed by Python's own `ast` module.
[src/hybridizer_ast.py](../src/hybridizer_ast.py) exports that tree as JSON,
and [native/ast/HybAst.cpp](../native/ast/HybAst.cpp) rebuilds it as C++ nodes.

The detour through JSON is deliberate. The transcoder was first written
against CPython's C AST, which stopped being a public API after Python 3.7
and changes shape between versions. The C++ side now owns its node model, in
the 3.7 vocabulary, and `hybridizer_ast.py` is the one place that adapts a
newer Python's tree to it. Supporting a new Python version is a change to
that file.

**Transcoding.** Two classes share the work, in
[native/transcoder](../native/transcoder).

- `Transcoder` handles expressions and statements. Each expression comes back
  as a `TypedExpression`: a piece of C++ text and the type it has. It keeps
  the scopes -- which names are locals or parameters, and of what type.
- `KernelWriter` handles functions and the module, through the target's
  dialect. It finds what a kernel calls, transcodes each callee once, and
  assembles the source: prototypes, device functions, then the entry point.
  Device functions come out in the order they were found, never in the order
  of their addresses in memory: `tests/source/golden_dump.py` checks the source under
  four memory layouts.

**Names.** A name is looked up as Python would: local and parameter first,
then the module the function is written in. What a module-level name is
decides what happens to it.

| The name is | It becomes |
|---|---|
| A number (`TILE = 16`) | A literal, folded in when the kernel is transcoded |
| A Python function | A device function, transcoded in its own module |
| A member of `math` | The runtime's function or constant of the same name: CUDA's and HIP's, or the software double's on Metal |
| An intrinsic (see below) | The C++ name it declares for the target |
| Anything else | A refusal that names it |

**Reserved names.** A Python name can be one the target's compiler gives a
meaning to: a kernel called `kernel` (an MSL keyword), a parameter `double`
or `this`, a local `new`, `half` or `INT_MIN` (a macro of the C library and
of `<metal_stdlib>`), or one of the runtime header's own (`hybpython`,
`return_t`, `threadIdx`). Each name a function binds -- the kernel's name,
its parameters, locals, loop and unpacking targets, a lambda's parameters
and the name it is bound to, a device function's parameters and locals --
that the target reserves is written `__hyb_<name>` in the generated source,
and every other name as it is spelled, so a kernel with nothing to rename
generates the same source as before. Attributes (`threadIdx.x`, `a.shape`),
keyword arguments' names, which are matched against the callee's Python
parameters, and module-level names, which are folded or resolved, are not
renamed. The lists are the target's dialect's
([native/core/TargetDialect.h](../native/core/TargetDialect.h), `IsReservedName`):
C++'s keywords and the runtime's names for every target, the C library's
names for CUDA and HIP, and for Metal the names its compiler was measured to
refuse -- or, for a parenthesised macro such as `INT_MIN` as a local of a
class type, to accept and read back as the macro, a wrong result with no
diagnostic. The renaming is one pass over the function's tree before it is
transcoded ([native/transcoder/ReservedNames.h](../native/transcoder/ReservedNames.h)),
and a message the transcoder raises spells the name back as the user wrote
it. A name the user writes beginning with `__hyb` is refused, by name: the
generated code's own names begin so, and a renamed `__hyb_X` could not
otherwise be told from a user's. A device compiler's diagnostic quotes the
generated source, and so the generated name.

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

**In and Out.** `x: In[NDArray[numpy.float64]]` and `y: Out[NDArray[numpy.float64]]`
say which way an array goes, as C#'s `[In]` and `[Out]` do; a bare `x: In`
or `y: Out` says it of an untyped array or a list. Both are importable from
`hybridizer`, and are read off the source by name like `NDArray`, so the
typed array inside is declared exactly as without them. The direction goes in
the kernel dict as `argdirections`, and only changes what
`launch(..., arrays="copy")` copies (see [4. launch](#4-launch-running-it)).
Two things are refused here, naming the parameter: `In` or `Out` around
anything but `NDArray[...]` -- `Out[int]` is a number, which is passed by
value -- and a store into an `In` parameter in the body of the function that
declares it, `x[i] = ...` or `x[i] += ...`. What the array is handed to is not
followed: a device function that writes it is not refused. A device
function's own parameters take the same annotations and the same refusals,
and that is all they do there: its arguments are already on the device.

**Device functions** become a struct with a static `call` and a `return_t`
typedef, so that a caller can name the return type before the body is seen.

**Refusals.** What the transcoder cannot express it refuses, at this step,
with a message naming the construct: `dict`, `try`/`except`, `with`,
`global`, a float used as an index, a store into an `In` parameter. A target refuses more by name, in its
dialect: Metal refuses `print` and recursion. A kernel that passes
`processfunction` should not fail for a reason that was knowable from its
source.

For the `saxpy` above, with a call to a helper `half()` added, the CUDA
output is:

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

The HIP source is the same text. The Metal source has the same body under a
different frame: the entry point is a `kernel void` that receives one
argument block and an arena (see [The runtime header](#the-runtime-header)),
unpacks its parameters into locals, and passes a `hyb_thread` -- the thread's
indices and its parts of the arena -- to every device function; `0.5` is
written from its bits, `hyb_double::from_bits(0x3FE0000000000000UL)`.
`hc["source"]` holds this text for any kernel; reading it is the first thing
to do when a kernel misbehaves.

### 2. compile, first half: the backend's compiler

The source is compiled with the runtime headers supplied in memory:

- **CUDA**: NVRTC, as C++14, for the architecture the device reports, capped
  at what NVRTC supports. Out comes PTX.
- **HIP**: hiprtc, for the device's `--offload-arch`. Out comes a code object.
- **Metal**: the system compiler, through `newLibraryWithSource`, in MSL 3.2
  with fast math off. Metal compiles source and has no include path, so the
  backend inlines the headers; the intermediate is that source, kept once it
  has compiled.

`compile(hc, boundscheck=False)` compiles without index checking (see
[Errors](#errors-on-the-device)).

This is the slow step, because the header is template-heavy: 0.05 to 0.3
seconds for a small kernel. It is done once per kernel.

### 3. compile, second half: a loadable image

CUDA's driver linker turns the PTX into a cubin. HIP's code object and
Metal's source are already what their runtimes load. The image is stored in
the dict as bytes. Metal caches what it compiles, so loading the same source
again costs about a millisecond.

### 4. launch: running it

```
launch(hc, gridx, gridy, gridz, blockx, blocky, blockz, shared, stream, *args,
       arrays="map")
```

The grid and block sizes are CUDA's terms, and mean the same on every
backend (Metal's threadgroups per grid and threads per threadgroup).
`shared` is the dynamic shared memory in bytes and `stream` a stream handle,
both usually 0; Metal sizes shared memory from the kernel's own `shared()`
calls and has one queue, so it ignores both. `args` are the kernel's
arguments, in order, and their number is checked against `argtypes`.
`arrays` is the one keyword, and says how numpy arrays reach the device (see
below).

**Arguments are marshalled by what they are.**

| Python value | On the device | How it gets there |
|---|---|---|
| `int`, `float`, `bool`, numpy scalar | `int`/`double` if annotated, else a `thing` | By value |
| `numpy.ndarray` | A `thing` pointing at a descriptor: data pointer, and a byte stride and a length per axis. The same for a typed array, whose dtype is checked against its annotation first | **Mapped, by default.** The array's memory is made visible to the device for the launch: page-locked and mapped under CUDA and HIP, its pages wrapped in a buffer with no copy under Metal, whose memory is unified. With `arrays="copy"`, copied to device memory and back |
| `DeviceArray`, from `device_array` | The same `thing` and descriptor as a numpy array, written when the device array was made, pointing at its device memory; a typed array's dtype is checked the same way | **Already there.** Nothing is mapped, copied or released, in either mode (see **Device arrays** below) |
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
  columns of a matrix -- are the same memory on the device. Host ranges that
  overlap are merged and mapped or copied as one; when mapping, so are ranges
  that share a page.
- What the kernel wrote is in the arrays when `launch` returns or raises.

A read-only array (`a.flags.writeable = False`) is not copied back, which is
how to say that an array is an input: the copy back is most of what an input
costs. When mapped, the flag changes nothing.

**In and Out.** A kernel can say the same from its side, on the parameter's
annotation (see [1. processfunction](#1-processfunction-python-to-gpu-source)),
and say it of an output too. With `arrays="copy"`:

| Parameter | Copied to the device | Copied back |
|---|---|---|
| `x: In[...]`, `x: In` | yes | no |
| `y: Out[...]`, `y: Out` | no, only allocated | yes |
| neither | yes | yes |

- Views merged into one range go as the range: it is sent if one of them is
  not `Out`, and brought back if one of them is neither `In` nor read-only.
  The same array passed as an `In` and as an `Out` goes both ways.
- An `Out` view that does not cover its whole span -- `a[::2]`, a column --
  is sent all the same: its range comes back whole, and the cells between
  its own would otherwise come back as whatever the device memory held.
- The cells of an `Out` array the kernel does not write come back as
  whatever the device memory held, which is not zero and not the caller's
  values. Nothing checks that a kernel writes every cell.
- In the default `arrays="map"` nothing is copied, so a direction changes no
  transfer: the kernel reads and writes the caller's memory either way.
- A list is copied in and read back after every launch, mapped or copied; an
  `In` list is not read back, and neither is anything it holds. A list's
  cells carry the type tags the device reads, so `Out` on a list changes
  nothing.
- `Out` is refused by `launch`, naming the parameter's position, for what
  cannot come back: a number, a tuple, a read-only array.

**Device arrays.** Every numpy array above is made visible to the device for
one launch and released after it. An array a kernel works on launch after
launch can stay on the device instead:

```python
buf = hybridizer.device_array(a)        # allocated on the device, a copied there once
hybridizer.launch(hc, ..., n, buf)      # no transfer: the kernel works in device memory
hybridizer.launch(hc, ..., n, buf)      # again, still none
result = buf.to_host()                  # a new numpy array with what is there now
```

- `device_array(a, arrays="copy")` takes any array a kernel can hold, and
  refuses what `launch` refuses in the same words -- an empty axis, a dtype
  no kernel can hold, a byte order that is not native. A view that is not
  contiguous (`a[::2]`, a column) is stored as its own cells, in C order.
- `device_empty(shape, dtype=float)` allocates the same object and copies
  nothing into it: for an array a kernel writes before anything reads it. Its
  cells are undefined until then, as `numpy.empty`'s are. The shape and dtype
  are read off a zero-stride numpy view of one cell, so the host allocates
  nothing either, and a dtype or rank no kernel can hold is refused as
  `device_array` refuses it.
- It is a snapshot: `a` and the device array are independent from then on, on
  every backend. On Metal, whose memory is unified, the copy is a `memcpy`;
  one semantics everywhere was preferred to a zero-copy view on one backend.
  `arrays="map"`, a device array that is a view of the host's memory, is
  refused by name until it exists.
- The object, `hybridizer.DeviceArray`, knows its `shape`, `dtype`, `ndim`,
  `nbytes`, `backend` and `device`. `to_host()` returns a new numpy array (made
  by numpy, which the extension does not link); `copy_from(a)` writes it again
  from an array of the same shape and dtype; `free()` releases the device
  memory, as collecting the object does. Using it after `free()` is refused;
  a second `free()` does nothing.
- As a launch argument it is accepted wherever a numpy array is, in either
  `arrays` mode, and nothing is transferred for it whatever `In` or `Out`
  say. Its descriptor is written once, when it is made, so a launch neither
  allocates nor copies for it. The same device array passed for two
  parameters is the same memory.
- Like a loaded module, it belongs to the backend and the context it was
  allocated in, and is refused anywhere else, saying why. A second `init`
  under CUDA makes a new context on top of the old one, which is never
  destroyed: a device array made before is refused, and its memory is left
  to the old context rather than freed under one that does not own it, until
  the process ends. HIP keeps each device's primary context, so a device
  array stays usable across an `init` on the same device, and is refused on
  another. Metal has one device for the life of the process. The python
  backend's device arrays are host memory, and refused by the others (see
  [The python backend](#the-python-backend)).
- `_transfer_info()` (internal) counts a device array's own copies with
  `launch`'s: `device_array` and `copy_from` to the device, `to_host` back.
  That is how the tests see that a launch given only device arrays moves
  nothing.

**The module is cached.** The loaded module is kept in the kernel dict and
reused while the backend's context and the image are the same. A new `init`
or a new link invalidates it.

**After the kernel**, `launch` waits for it, reads back the error cell (see
below), releases the arrays, reads lists back, and only then raises whatever
the kernel raised.

## The runtime header

[src/hybridizer/include/hybpython.core.h](../src/hybridizer/include/hybpython.core.h)
is the Python semantics, written once in C++. Every kernel includes
`hybpython.cuh`, which includes the target's prelude and then the core. The
preludes say how a target spells qualifiers, thread indices, atomics, the
trap and printf: [hybpython.cuda.h](../src/hybridizer/include/hybpython.cuda.h),
[hybpython.hip.h](../src/hybridizer/include/hybpython.hip.h) and
[hybpython.metal.h](../src/hybridizer/include/hybpython.metal.h). The headers are
shipped inside the package and handed to the compiler with every kernel.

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
  shared buffer are both presented as a one-axis array, so they need no
  indexing code of their own.

What the core needs from a target is a handful of macros and capability
flags (`hyb_global`, `hyb_local`, `HYBPY_HAS_TRAP`, `HYBPY_HAS_ATOMIC64`...),
which the CUDA and HIP preludes define to CUDA's own tokens, so that the
core costs them nothing; `tests/source/ptx_equiv.py` compares the PTX of two trees
whenever the header changes.

### Metal

Metal differs from CUDA in four ways that reach the core, and its prelude
deals with them.

- **No double.** Apple GPUs have no fp64 unit. By default, `double` is defined to
  `hyb_double`, IEEE-754 binary64 done in 64-bit integer arithmetic (see
  [The software double](#the-software-double)). The core and the generated
  code keep writing `double`. With `processfunction(f, target="metal",
  precision="single")`, arithmetic uses Metal float throughout the kernel and
  its device functions. Argument slots still occupy 24 bytes. Python floats
  in a tagged value use a four-byte payload and the two components of a
  complex number use four bytes each. The launcher checks floating-point
  array dtypes before dispatch, including arrays nested inside lists or tuples.
  Every backend accepts `precision`; `"double"` and `None` change nothing.
  `"single"` where it is not implemented yet -- CUDA, HIP, the python
  backend -- is a `hybridizer.PrecisionWarning` (a `UserWarning`, raised by
  `WarnSinglePrecision` in `Compile.cpp`, attributed to the caller's line
  past the package's own frames) and a double kernel. A single-precision
  kernel compiled or launched under CUDA or HIP is transcoded again for it in
  double, after the warning, so a warning made an error leaves the dict as it
  was; the python backend leaves the dict alone and warns at each `compile`
  and `launch`.
  What single precision changes without a word, measured on an M5 Pro (each
  right in double): an integer through a float is exact only to 2\*\*24
  (`int(n * 1.0)`, `n = 50000001`, gives 50000000; an int64 cell of 16777217
  times `1.0` stores 16777216); `4294967295 / 4294967296.0 < 1.0` is false,
  so a uniform draw reaches 1.0 and `log(1 - u)` meets zero; an argument or
  literal past about 3.4e38 is infinity (`1e39 * 1e-10` is `inf`); Metal
  flushes subnormals in subtraction and comparison (`1e-40 == 2e-40` is
  true); and `math.isclose`'s default `rel_tol` of 1e-09 is below float32's
  2\*\*-24, so it holds only for equal (or flushed) values: ten additions of
  0.1 give 1.0000001, not close to 1.0.
- **Address spaces.** MSL 3.2, the language of macOS 15, wants one on every
  pointer and reference. Everything a `thing` can point at lives in `device`
  memory: the lists a kernel builds and its `shared()` buffers are carved out
  of an *arena*, one device buffer holding every block's part and then every
  thread's, sized at launch from what the kernel declared. Locals are
  `thread`, string literals `constant`.
- **No globals.** The cell a `raise` writes to is a function constant holding
  its device address, set when the pipeline is built. The cell is the
  process's first allocation, so its address -- and the specialised pipeline
  Metal caches -- is the same from one run to the next. Thread indices travel
  in a `hyb_thread` passed to every generated function.
- **No trap, no 64-bit atomics, no `long long`.** A trap writes a code into
  the error cell and returns (see [Errors](#errors-on-the-device)). An
  atomic add on a float64 or int64 cell is reported as a `TypeError`.

#### Precision on the 3×3 box blur

The Python box blur sample, run with radius 1 on an Apple M5 Pro (macOS
27.2.1), produced the times below for 2048 × 2048 pixels. Each column gives
the median of 12 synchronous Python launches after three warmups. The
variants rotate through the same launch order. Resident runs include dispatch
and synchronization. The copy column also includes the transfers requested by
`arrays="copy"` on host arrays.

| Arithmetic | Input and output dtype | Resident | With copies |
|---|---|---:|---:|
| Emulated FP64 | float64 | 5.637 ms | 13.931 ms |
| Emulated FP64 | float32 | 5.951 ms | 10.406 ms |
| Native FP32 | float32 | 4.031 ms | 8.508 ms |

All variants start with identical pixel values drawn in float32. At fixed
float32 storage, FP32 arithmetic speeds up the resident launch by 1.48×.
Every FP32 pixel matched the NumPy FP32 blur, including the clamped edges.
The maximum absolute difference from the NumPy FP64 blur was 1.52 × 10⁻⁷
on inputs in [0, 1). The benchmark uses the sample's unannotated Python
kernel with a runtime radius.

Run `PYTHONPATH=src python tests/gpu/metal_blur.py` to reproduce the comparison.

### Intrinsics

The GPU's own names reach a kernel through *intrinsics*: Python objects that
declare "this name is that C++ name". The transcoder emits the C++ name
instead of transcoding a body.
[src/hybridizer/intrinsics.py](../src/hybridizer/intrinsics.py) declares the standard
ones: `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, `syncthreads()`,
`shared(dtype, count)` and `atomic_add(a, i, v)`, which every prelude
defines. Its `intrinsic` and `intrinsic_type` decorators declare new ones,
with a spelling per target where they differ --
`@intrinsic("cuda_name", returns=float, metal="metal_name")` -- and a target with no
spelling is refused by name.

On the host these names do something harmless -- `threadIdx.x` reads 0 -- so
a kernel can also be called as ordinary Python. Under a launch of the python
backend they are the real thing for the GPU thread being run, and outside
one they go back to that (see [The python backend](#the-python-backend)).

## The software double

[hyb_double.metal.h](../src/hybridizer/include/hyb_double.metal.h) is binary64 on
Apple GPUs. `+`, `-`, `*`, `/`, `sqrt`, the conversions, `floor`, `ceil`,
`trunc` and `round` are correctly rounded, with subnormals, infinities and
NaNs, so arithmetic gives Python's results bit for bit. Every function of
`math` that the other backends map is there too:

| Functions | From | Measured against Python on macOS |
|---|---|---|
| `exp`, `log`, `log2`, `log10`, `pow`, `expm1`, `log1p` | fdlibm (FreeBSD msun) | within 1 ulp |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` | fdlibm; the argument reduced modulo pi/2 in integer arithmetic (Payne-Hanek) | within 1 ulp |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | fdlibm | within 2 ulps |
| `erf`, `erfc` | fdlibm | 4 and 7 ulps; the same bits as fdlibm itself below 1.25 |
| `hypot`, `fmod` | fdlibm | within 1 ulp; `fmod` exact |
| `remainder`, `gamma`, `lgamma` | CPython's own code, which is what `math` computes on every platform | `remainder` exact; `gamma` and `lgamma` within 9 ulps, near their poles |

The functions are templates of `hyb_double`, so that the Metal compiler
resolves their overloaded operators only in the kernels that call them.
SoftFloat, fdlibm and CPython's notices are in [NOTICE](../NOTICE).

What it costs: an arithmetic-bound kernel pays for every operation, a
memory-bound one barely notices. The matrix product of the samples runs at
about 20 GFLOP/s on an M5 Pro, transfers included.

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

**Traps.** What the runtime cannot continue from -- an operation on a value
of the wrong type, a float used as an index when the type was only known at
run time, a rank mismatch -- traps. Under CUDA and HIP that stops the kernel:
`launch` fails with `CUDA_ERROR_LAUNCH_FAILED` (or HIP's), the context does
not survive, and the process has to be restarted. Metal has no trap: the
thread writes a reserved code into the error cell and returns, and `launch`
raises a `RuntimeError`, after which the device is still usable.

## What it costs

The fixed cost of a launch, for a kernel of one block of 32 threads, measured
over 2,000 launches:

| | No array | One array, mapped | One array, copied |
|---|---|---|---|
| CUDA 13.0, RTX 3060 Ti, Linux | 32 µs | 350 µs | 185 µs |
| CUDA 13.0, RTX 4070 Laptop, Windows 11 | 75 µs | 1.3 ms | |
| HIP, ROCm 7.2, RX 9060 XT, Linux | 100 µs | 263 µs | 380 µs |
| Metal, M5 Pro, macOS | 148 µs | 153 µs | 145 µs |

Transcoding and compiling a small kernel takes 0.05 to 0.3 s, once.

Two consequences follow.

- **The marshalling dominates short kernels.** A vector add moves its arrays
  more than it computes on them, and can run slower than numpy on the CPU.
  hybridizer pays off when the kernel does real work per element.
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

Under CUDA and HIP a mapped array is host memory, and the device reads it
across the bus. What that costs depends on where the kernel reads next.
These are whole launches, transfers included, on an RTX 3060 Ti with CUDA
13.0; the last column is `arrays="copy"` with the inputs marked read-only.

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
- **A device array** (see [4. launch](#4-launch-running-it)) when the same
  array goes to launch after launch: it is copied once, and each launch then
  reads it where a copied array is read, without the copies.

A copy also needs the device to have room for the arrays, which mapping does
not. On Apple Silicon the memory is unified: a mapped array is already where
the GPU reads, and the two modes cost about the same.

## The python backend

The python backend runs a kernel without a GPU, by calling the function
`processfunction` kept in the kernel dict once per GPU thread, in this
interpreter, with the intrinsics behaving as they do on a device. It is
hundreds of times slower than a GPU. It is there so that the package can run
a kernel on a machine with no usable GPU, and so that a kernel can be
debugged with ordinary Python tools, down to choosing how its threads are
scheduled. It checks the algorithm and its threading, not the generated code:
see [What it does not check](#what-it-does-not-check).

It is chosen by `hybridizer.init("python")` or `HYBRIDIZER_BACKEND=python`,
and never otherwise -- not even when no GPU is usable, since falling back
without a word to something this slow would be a trap; `init()`'s refusal
then says that it exists. `backends()` lists it last, always usable;
`devices()` lists its one device, the interpreter, with the machine's memory.
What only it has is in `hybridizer.python`. Its code is in
`src/hybridizer/_interpreter.py`, and `src/hybridizer/_dispatch.py` wraps the
seven entry points it has to see first (`init`, `backends`, `devices`,
`processfunction`, `compile`, `launch`, `device_array`), each calling straight
through to the extension when another backend is in use. There is no C++ for
it.

**It refuses what the transcoder refuses.** `processfunction` still
transcodes, for CUDA unless `target=` names another, and raises the
transcoder's own error, so that a kernel that runs here is one that can ship.
`hybridizer.python.strict = False`, or `HYBRIDIZER_PYTHON_STRICT=0`, turns a
refusal into a `hybridizer.python.TranscodeWarning` carrying the transcoder's
message, and the kernel dict is marked `target: "python"`: it runs here, and
`compile` and `launch` under a GPU backend refuse it by name.

**The kernel dict travels.** `compile` has nothing to compile: it records
`boundscheck`, as every backend does, and answers the same dict; `launch`
still wants it called, since a GPU would. A dict compiled under a GPU backend
runs here as it is, and one made here is transcoded again by a GPU backend's
`compile`, as any dict written for another backend is.

**`launch` takes what it takes on a device**, with the same refusals, in the
extension's words: the number of arguments, the eight integers, `arrays=`, an
`int` or `float` parameter given something else, an `NDArray[...]` parameter
given another dtype or not an array, a dtype no kernel can hold, an empty
axis, more than four axes, a byte order that is not native, a function, a
grid or a block with no thread, and a block of more than 1024 threads. A
numpy scalar arrives as the Python number it holds. A numpy array is handed
over as itself, so the kernel writes into the caller's memory; a read-only
one is an input under `arrays="copy"` (the kernel writes into a copy of its
own) and written through under `"map"`, as on a device. A list is handed
over as itself, its numpy scalars turned into Python numbers, as a device's
read-back leaves it; a tuple is a new tuple.

**In and Out** mean what they mean on a device, read from the kernel dict's
`argdirections`. Under `arrays="copy"` an array whose memory a device would
not bring back -- an `In` or a read-only array, unless a view of the same
memory passed for a parameter that is neither overlaps it -- is an input: the
kernel writes into a copy of its own. The same array passed as an `In` and as
an `Out`, or views of it, are one range, which comes back: the kernel works
in the caller's memory. An `In` list is not read back, in either mode, nor
anything it holds. `Out` given a number, a tuple or a read-only array is
refused by `launch`, naming the parameter, in the extension's words. Mapped,
a direction changes nothing. Under strict, the default, a store into an `In`
parameter is refused by `processfunction`, which transcodes.

**Device arrays** are the host's memory, which is this backend's device
memory: `device_array(a)` copies `a`'s cells once, contiguous, into a numpy
array of its own, held by a `hybridizer.python.DeviceArray`. It has the
attributes and methods of the extension's `DeviceArray` and their meaning --
a snapshot; `launch` hands the kernel its cells, in either mode and whatever
`In` or `Out` say, so what a launch writes is there for the next;
`to_host()` is a new array, `copy_from(a)` writes it again, `free()` lets it
go -- and the same refusals in the same words: `arrays="map"`, what `launch`
refuses in an array, another shape or dtype for `copy_from`, a typed
parameter given another dtype, use after `free()`. A device array belongs to
the backend that made it, as on the GPUs: a GPU backend's `launch` refuses
this backend's, saying it was allocated under python, and this backend's
`launch` refuses a GPU backend's, saying which backend allocated it, rather
than read device memory with a GPU's copy. Their methods are their own
backend's: a `hybridizer.python.DeviceArray` needs none, and works under any;
a `hybridizer.DeviceArray` talks to the GPU backend that made it, which
`init("python")` leaves as it was.

### Threads

By default the GPU threads run one at a time, block after block and thread
after thread in ascending order, switching only at `syncthreads()` and when
a thread ends: a run is reproducible, and a breakpoint stops one thread while
the others are parked. A kernel the code shows cannot reach `syncthreads()`
-- itself, through a device function, under another name -- runs in a plain
loop on the calling thread. Any other runs one block at a time, on one OS
thread per GPU thread of the block, named after it (`block (0, 0, 0) thread
(5, 0, 0)`), so that no more than a block's worth of threads is alive; when
the code cannot be read, threads are used. A thread that ends, raising or
not, is not waited for at a barrier.

| `hybridizer.python.` | Default | |
|---|---|---|
| `strict` | `None`: `HYBRIDIZER_PYTHON_STRICT`, on unless `0`, `false`, `no` or `off` | See above |
| `order` | `"ascending"` | `"descending"`, or `"random"`: the blocks, and the threads of a block, and for `random` a new draw for each round between barriers |
| `seed` | `0` | The seed of `"random"` |
| `free_running` | `False` | `True`: the threads of a block are real OS threads running at once, with a real barrier. The backend requests a short interpreter switch interval to shake out races (10 microseconds, or 1 millisecond on Windows). Blocks still run one after the other |
| `only` | `None` | The GPU threads to run, the others never starting: a function `(block, thread) -> bool`, or `(block, thread)` pairs, each an `(x, y, z)` tuple or an int for `x`. A barrier then waits for the threads that run, and only those: what the others would have written before it is not there |

Each launch reads them; `hybridizer.python.options(order="random", seed=3)`
changes some for the length of a `with` block.

The intrinsics learn which GPU thread they are called from through a
thread-local, `hybridizer.intrinsics._device`, which the backend sets on the
OS thread running one. `threadIdx.x` and its siblings are descriptors in
their class: the class, its name and its `x: int` annotations, which are what
the transcoder reads, are unchanged, and `tests/source/golden_dump.py` checks
that the generated source is. Outside a launch, and on any other OS thread
during one, they answer what they always have. `shared()` gives every thread
of a block the same array for one call site, zeros when the block starts;
`atomic_add` is indivisible in every schedule, adds in the cell's type and
answers the old value.

**Errors** are what they are on a device: the first thread to raise is
recorded, the others run on, and `launch` raises it once they are done, with
where it came from in the message -- `(raised in kernel spread by thread (3,
0, 0) of block (0, 0, 0), in spread, divide.py line 7)`, which holds the
function and the line a device's message does. A builtin exception keeps its
type and its traceback, which ends at the kernel's line; another class is a
`RuntimeError` naming it, as on a device, with the exception itself as its
cause. An index outside a numpy array is worded as the device words it,
`index out of bounds on axis 0 of an array`, then numpy's own message.

**Ctrl-C** stops a launch, in every schedule. `KeyboardInterrupt` reaches
only the thread that called `launch`. A launch given up -- by it, by
`SystemExit`, or by a debugger told to quit in any GPU thread -- starts no
more GPU threads, wakes those parked by the scheduler or waiting at a
barrier, which give up there, and interrupts each one still running the
kernel's own code on an OS thread, by raising an internal exception in it
(CPython's `PyThreadState_SetAsyncExc`, through `ctypes`) -- again every 50
milliseconds while it is still there, since a kernel kept with strict off may
swallow one in a bare `except`. Not one in the backend's own code, which
would leave an event unset or a lock held. `launch` waits for them, a second
at most, and raises once they are gone -- `KeyboardInterrupt` for Ctrl-C --
so that nothing writes into the arrays after it has. An ordinary exception a GPU thread
raises changes none of this: the others run on, as on a device.

The limit is CPython's: the exception arrives at a thread's next bytecode,
not inside a call into C. A thread still busy in one -- `time.sleep`, a large
numpy operation -- when the second is up is left running, a daemon that does
not hold up the process's exit, and `launch` raises without it; the call may
still write into an array until it returns, and then the thread gets the
exception, or, if the kernel swallows that too, stops at its next barrier.
Where `PyThreadState_SetAsyncExc` cannot be had -- another implementation of
Python, a build without `ctypes` -- nothing is interrupted, and a thread in
the kernel's code runs on, a daemon, to its next barrier or its end. On the
calling thread, where a kernel with no barrier runs, Ctrl-C is the kernel's
own `KeyboardInterrupt`, which it may catch as any Python code may.

**A cell is read and written as the device reads and writes it.** Each
numpy array the kernel can reach -- an argument, typed or not, at any depth
of lists and tuples, the copy `arrays="copy"` makes of an input, a device
array's cells, a `shared()` array -- is handed to it as a view of the same
memory, still an `ndarray`, whose cells read as the Python number the device
computes with: a `float` for a float32 or a float64 cell, an `int` for an
integer one, a `bool`. numpy's own scalar would not do: numpy 2 adds a
float32 scalar and a Python float in float32 (NEP 50), so `a[i] + 1e-8 !=
a[i]` was false here and true on the device. A number stored into a cell is
converted as the device's `np_poke` converts it, whichever numpy this is:
into an integer cell, modulo 2\*\*bits, a float first truncated toward zero
into a 64-bit integer; into a float32 cell, rounded, and past its
range an infinity, without numpy's warning; into a float cell, an integer as
the 64-bit integer the device holds; into a bool cell, the number's truth.
An array or a sequence stored, into a slice or a cell, is numpy's to store,
and so is a complex number anywhere but into a bool cell. `atomic_add` adds
the same way: the value converted to the cell's type, then added, and the
sum wrapped or rounded as a store does. NaN, an infinity or a float past
the 64-bit range stored into an integer cell is the one store that is not
the device's: C leaves that conversion undefined and the devices disagree
(NaN into a uint64 cell is 0 on Metal and HIP and 2\*\*63 on CUDA; 1e40 into
an int32 cell is -1 on Metal and CUDA and 0 on HIP). Here NaN gives 0 and
a float past the range its nearest end, as on Metal, and nothing is raised.
The caller never sees the view: after the launch its lists hold the arrays
they held, its arrays are its own, and a device array's `to_host()` is a
plain array. A cell read costs about 170 ns instead of 30.

### What it does not check

The kernel runs with Python's semantics, the device with the transcoder's.
Where they differ, the python backend does what Python does:

- **Integers are unbounded here** while they are computed, 64 bits on the
  device. A cell stores one wrapped, as the device does, so a sum, a
  difference or a product past 2\*\*63 stored into a cell gives the device's
  answer; a division, a comparison or a conversion to float made before the
  store does not, nor does one stored into a list, which holds it as it is.
- **A division by zero raises** `ZeroDivisionError` here.
- **An index outside its array raises** `IndexError` and the thread stops;
  on the device the access is skipped (a read gives zero) and the thread
  carries on. Any exception ends its thread here, where a device thread
  carries on from the caller.
- **A uint64 cell at or past 2\*\*63** reads here as the Python int it
  holds; the device reads it into a signed 64-bit integer, so it is negative
  there.
- **A complex number stored into a real or an integer cell** raises numpy's
  `TypeError` here; the device stores 0.
- **`numpy.float32(x)` in a kernel** is numpy's scalar here, and what is
  computed with it stays in float32 under numpy 2. The transcoder refuses
  the call -- `numpy` is a module, which a kernel cannot name, and `float32`
  imported from it is not a function it can read -- so only a kernel kept
  with strict off gets this far.
- **What the device checks at a subscript is not checked**: an array of the
  wrong rank for its annotation, an array handed to a device function whose
  `NDArray` annotation says another dtype. A row taken from an array of two
  axes and subscripted again, `m[1][2]`, reads a cell here and traps on the
  device.
- **Shared memory starts as zeros** here; on a device it is not
  initialised, and a kernel must not count on it.
- **A device's limits** beyond 1024 threads a block are not checked -- grid
  sizes, `blockDim.z`, the size of shared memory -- and neither is Metal's
  lack of 64-bit atomics. `print` and recursion, which the Metal transcoder
  refuses, are refused here only under `target="metal"`.
- **The order is not a GPU's.** A GPU runs a warp's threads in step; here
  one thread runs to its barrier, or its end, before the next starts. A
  kernel with a race may give another answer here, which is the point:
  `tests/gpu/gpu_endtoend.py` has one, recorded (`from_the_end`).
- **An `Out` array is handed over as itself** under `arrays="copy"`: the
  kernel sees what the caller's array held, and a cell it does not write
  keeps the caller's value. A device does not send an `Out` array, and such
  a cell comes back as whatever the device memory held. A kernel that reads
  an `Out` cell before writing it, or does not write them all, is wrong on a
  device and is not caught here.
- **Nothing is copied to a device**, so `_transfer_info()` counts nothing,
  and views of one array that are all inputs get a copy each where a device
  copies their range once: a kernel that writes one, through a device
  function, does not see it through the other.
- **A kernel kept with strict off has no `argdirections`**: the transcoder
  refused it before recording them. Its `In` and `Out` are not read, and it
  goes both ways, as a kernel dict without the key does on a device; a store
  into an `In` parameter, which is what strict refuses, runs.
- **A device array made here is not a `hybridizer.DeviceArray`**, the
  extension's type, which cannot be derived from: `isinstance` with
  `hybridizer.python.DeviceArray` names it.

`tests/gpu/coverage.py`, `gpu_endtoend.py` and `auto_backend.py` run under
it with `HYBRIDIZER_BACKEND=python`, and each difference a stage meets is
recorded at the bottom of `gpu_endtoend.py` with its reason; the coverage
record holds as it is: the 194 of 235 cases it records as running on CUDA
run, and the others fail or are refused as recorded.

### Debugging a kernel

A conditional breakpoint on a kernel's line stops the GPU thread it names,
with the other threads of its block parked:

```python
# debug_sum.py
import numpy
import hybridizer
from hybridizer import shared, syncthreads, threadIdx

def block_sum(a, out):
    buf = shared(numpy.float64, 8)
    i = threadIdx.x
    buf[i] = a[i]
    syncthreads()
    s = 4
    while s > 0:
        if i < s:
            buf[i] = buf[i] + buf[i + s]
        syncthreads()
        s = s // 2
    if i == 0:
        out[0] = buf[0]

hybridizer.init("python")
hc = hybridizer.compile(hybridizer.processfunction(block_sum))
out = numpy.zeros(1)
hybridizer.launch(hc, 1, 1, 1, 8, 1, 1, 0, 0, numpy.arange(8.0), out)
print(out[0])
```

```
$ python -m pdb debug_sum.py
> debug_sum.py(1)<module>()
-> import numpy
(Pdb) b 13, threadIdx.x == 1
Breakpoint 1 at debug_sum.py:13
(Pdb) c
> debug_sum.py(13)block_sum()
-> buf[i] = buf[i] + buf[i + s]
(Pdb) p threadIdx.x, s, buf[i], buf[i + s]
(1, 4, np.float64(1.0), np.float64(5.0))
(Pdb) c
> debug_sum.py(13)block_sum()
-> buf[i] = buf[i] + buf[i + s]
(Pdb) p threadIdx.x, s
(1, 2)
(Pdb) clear 1
Deleted breakpoint 1 at debug_sum.py:13
(Pdb) c
28.0
```

The second stop is the same thread one round later, after the barrier.
Wrapping the launch in `with hybridizer.python.options(order="descending"):`
runs the threads the other way round, `only=[(0, 1)]` runs thread 1 alone,
and an exception a kernel raises leaves `python -m pdb`, or `pdb.pm()`, at
the kernel's line, where the locals are the thread's (`threadIdx.x` reads 0
again there: the launch is over).

From Python 3.14, `python -m pdb` and `breakpoint()` trace only the thread
they start on, which is where a kernel with no barrier runs but not one with
a barrier. For those, start the debugger with pdb's other backend instead,
`import pdb; pdb.Pdb(backend="settrace").set_trace()` before the launch: the
threads the backend starts take on the debugger of the thread that launched,
when that debugger is a settrace one and `threading.settrace` has not been
given another.

### What it costs

On an M5 Pro, with CPython 3.12, the samples take 0.2 to 15 seconds each at
their own sizes -- 42 seconds for all seven -- except the tiled matrix
product, which is n^3 interpreted operations and two barriers per tile: 0.3
seconds at 64x64, 7 at 200x200, about a quarter of an hour at 1000x1000;
`samples/common.py` gives it 200 under this backend. Running a kernel in a
loop adds 0.08 microseconds per GPU thread to the kernel's own work (an
empty kernel over a million threads takes 0.08 seconds); each barrier a
thread reaches costs about 5 microseconds more, a switch between OS threads
(65,536 threads through ten barriers each: 3.6 seconds).

## Where things are

Everything is in this repository: the CPython extension and the runtime
headers.

| Path | What it is |
|---|---|
| `native/module/Module.cpp` | The extension module: its method table and init, the errors, backend selection; `Module.h` is what its files share |
| `native/module/Compile.cpp` | `processfunction`, `compile`: transcode, JIT-compile, link |
| `native/module/Launch.cpp` | `launch`: marshal, run, report what the kernel raised |
| `native/module/DeviceArray.cpp` | `device_array` and `DeviceArray`: an array kept in device memory across launches |
| `native/runtime/Backend.h` | What the extension asks of a GPU runtime; nothing else names one |
| `native/runtime/BackendRegistry.cpp` | The registry: which backends exist, which one is active |
| `native/runtime/Marshaller.*` | Python arguments to device parameters, and back; a lambda argument is transcoded through the function `launch` hands it |
| `native/runtime/DeviceArray.h` | What the marshaller reads of a `DeviceArray`; its type is defined by the module |
| `native/runtime/ModuleCache.*` | A kernel's loaded module, kept in its dict between launches |
| `native/backends/DynamicLibrary.*` | `dlopen` and `LoadLibraryEx` behind one interface |
| `native/backends/CLibraryNames.h` | The C library's names and CUDA's vector types, which CUDA's and HIP's dialects reserve |
| `native/backends/cuda/CudaBackend.cpp` | The CUDA backend: its dialect, the driver API and NVRTC |
| `native/backends/cuda/CudaApi.*` | The driver and NVRTC calls, declared here and loaded at run time |
| `native/backends/hip/` | The HIP backend, the same way: its dialect, the HIP runtime and hiprtc, loaded at run time |
| `native/backends/metal/MetalBackend.mm` | The Metal backend, Objective-C++, built on macOS only: buffers by GPU address in a residency set, `arrays="map"` by wrapping the host's pages, a pipeline specialized with the error cell's address |
| `native/backends/metal/MetalDialect.cpp` | Metal's dialect row, on every platform, so the Metal source can be generated (and checked against `tests/source/golden/metal`) anywhere; `MetalUnavailable.cpp` stands in for the backend elsewhere |
| `native/core/TargetDialect.h` | What the generated source spells differently per GPU language, and the names it reserves; each backend owns its row |
| `native/transcoder/Transcoder.*` | Expressions, statements, scopes and types; `Scope.h` is a function's symbols |
| `native/transcoder/Disassembler.*` | A function rebuilt from its bytecode, for when its source cannot be read |
| `native/transcoder/KernelWriter.*` | Functions, device functions, module assembly, for any dialect; `KernelFunctions.h` holds what it assembles |
| `native/transcoder/ReservedNames.*` | The names a function binds that the target reserves, renamed `__hyb_<name>` before it is transcoded, and spelled back in messages |
| `native/transcoder/TranscoderApi.*` | The C entry points through which `KernelWriter` drives the `Transcoder` |
| `native/transcoder/HybType.*` | The transcoder's model of C++ types |
| `native/transcoder/StringBuffer.h` | `stringbuffer`, the text every statement, expression and module is formatted into; it grows to what it holds |
| `native/core/` | What every part shares: `Python.h` and the CPython and MSVC compatibility shims, `Errors.h` (the error codes and the error stack) and `TargetDialect.h` |
| `native/ast/HybAst.*`, `src/hybridizer_ast.py` | The Python AST, from `ast` through JSON to C++ |
| `src/hybridizer/__init__.py` | The package; points the loader at NVRTC (pip's or a toolkit's) before loading the binary |
| `src/hybridizer/intrinsics.py` | The intrinsics a kernel imports, re-exported as `hybridizer.threadIdx`... |
| `src/hybridizer/cuda.py` | What only the CUDA backend has: `initcuda`, `cudajitcode`, `ptxlinkcode` |
| `src/hybridizer/python.py` | What only the python backend has: `strict`, `order`, `seed`, `free_running`, `only`, `options()`, `TranscodeWarning`, `DeviceArray` |
| `src/hybridizer/_interpreter.py` | The python backend: a launch's arguments and their directions, device arrays, the schedules, what a thread raised |
| `src/hybridizer/_dispatch.py` | `init`, `backends`, `devices`, `processfunction`, `compile`, `launch` and `device_array`, wrapped so the python backend sees them first |
| `src/hybridizer/include/` | The runtime headers: `hybpython.core.h`, shared, behind a prelude per target (`hybpython.cuda.h`, `.hip.h`, `.metal.h`); `hyb_double.metal.h` is binary64 in software for Metal |
| `samples` | Runnable, self-checking samples |
| `docs` | This file |
| `notebooks` | A guided tour of the API (`api/`), a sample (`samples/`), and the language reference walked through (`language-reference/`) |
| `tests` | The test scripts below; `tests/fixtures` holds the helper modules some of them import |
| `third_party/nlohmann/json.hpp` | nlohmann/json, which `HybAst.cpp` reads the AST with |
| `setup.py`, `pyproject.toml` | The build, and the wheels for PyPI |

### Layers

Each directory of `native/` is a layer, and the layers depend one way:

```
module     -> transcoder, runtime, core
transcoder -> ast, core
ast        -> core
runtime    -> core
backends   -> runtime, core
```

Each `backends/<vendor>/` is a layer of its own, which no other layer
includes. Nothing outside `native/backends/` includes a vendor header or
calls a vendor function, or one of a backend's own (`MetalDialect()`): a
capability the rest needs becomes a method of `hybpy::Backend` -- which
formats a backend implements is `dialectFor`, the backend in use is asked
for it -- and the registry (`runtime/BackendRegistry.cpp`) is the one place
that names each backend's instance. Where the dependency has to point the
other way, it is handed in: the marshaller transcodes a lambda argument with
the function `launch` gives it, and reads a `DeviceArray` through a header
in `runtime/` whose type the module defines.

`tests/native/layering_check.py` checks this from the `#include` lines and
the calls, with no build, in CI (the `layering` job). What still bends the
rule is listed in its `EXCEPTIONS` table, each entry with its reason; an
entry that no longer matches anything fails the check too.

## Building and testing

Build the extension in place, from the root of the repository, with a C++
compiler -- no GPU toolkit, see the README:

```
python setup.py build_ext --inplace
```

The binary lands in `src/hybridizer`, beside the Python sources; a script
run from the checkout needs `src` on `PYTHONPATH`, unless it puts it there
itself as `verify.py` and `golden_dump.py` do.

On Windows this needs an "x64 Native Tools Command Prompt for VS 2022"; on
macOS, Xcode's macOS 15 SDK or later. On Linux, `tests/gpu/in_container.sh`
describes a container that has everything.

The GPU tests run on whichever backend `init()` picks; `HYBRIDIZER_BACKEND`
chooses one, and `HYBRIDIZER_BACKEND=python` runs them with no GPU at all.

| Script | Checks | Needs |
|---|---|---|
| `tests/native/ast_roundtrip.sh` | The AST round trip: source to JSON to C++ nodes | A Python with its headers |
| `tests/native/layering_check.py` | The [layers](#layers) of `native/`, read from its `#include` lines and calls | Python alone, nothing built |
| `tests/source/golden_dump.py --check` | The source generated for every kernel of the tests and samples, for each target, and for Metal again with `precision="single"` (`golden/metal-single`, refusals included), against `tests/source/golden` | The extension, on any system |
| `tests/source/metal_compile.py` | Those Metal sources, both precisions, compiled as MSL 3.2, for macOS 15 | Xcode's Metal toolchain |
| `tests/install/no_gpu_check.py` | What a machine without a GPU sees: it imports, it transcodes, and it says why each backend cannot run | The installed package |
| `tests/gpu/gpu_endtoend.py` | Whole kernels, end to end, against numpy | A GPU |
| `tests/gpu/auto_backend.py` | The backend and device chosen without `init`, kernels transcoded again for another backend, `devices()` | A GPU |
| `tests/gpu/coverage.py` | One small kernel per language construct, each recorded as working or refused, per backend | A GPU |
| `tests/gpu/reserved_names.py` | Python names the targets reserve, in every position: renamed for each target, messages that name them as written, each kernel run; `--all-names` tries every name the backend in use reserves as a local, a parameter, a lambda and a kernel name | The extension; the backend `init()` picks, or `HYBRIDIZER_BACKEND=python`, to run them |
| `tests/python/python_backend.py` | What only the python backend has: its schedules, barriers, shared memory and atomics on the host, its strictness, In and Out and device arrays on the host, a cell read, stored and added to as a device does (compared with a GPU where there is one), a kernel dict and device arrays taken to a GPU and back, pdb; and `precision`'s `PrecisionWarning` wherever single precision is not implemented | The extension; a GPU too for the round trips |
| `tests/gpu/metal_precision.py` | Metal's `precision="single"`: rounding, argument and list layouts, the FP32 `math` functions, subnormals, float64 refusals, the warning elsewhere. By hand: no CI runner has a usable Metal | Metal; elsewhere it says so and exits 0 |
| `tests/gpu/metal_blur.py` | A benchmark, not a test: FP64 against FP32 arithmetic on the 3×3 box blur (see above) | Metal |
| `tests/verify.py` | All of the above, plus the header compiled offline by `nvcc` for host and device | A CUDA toolkit and GPU |
| `tests/source/ptx_equiv.py` | The PTX of every kernel, to compare two trees when the runtime header changes | A CUDA GPU |
| `samples/run_all.py` | The seven samples; one a GPU cannot run says why and is skipped | A GPU, or `HYBRIDIZER_BACKEND=python` |

`coverage.py` is the reference for what the language support is: a construct
is supported when it has a case there that runs. Where a backend cannot run
one -- Metal's 64-bit atomics, device printf on an AMD GPU without PCIe
atomics -- the case says why, and its failure there is not a regression.

The hosted CI builds the extension and checks the generated source on Linux,
macOS and Windows, compiles the Metal sources on macOS 15, and runs the GPU
tests and the samples there under the python backend. On a GPU they run on
private machines, never on runners attached to this repository.

## Limits

- **A kernel returns nothing.** It writes into its arrays; the functions it
  calls may return values.
- **No Python objects on the device** beyond numbers, numpy arrays, lists and
  tuples: no `dict`, no strings, no user classes.
- **No exceptions inside a kernel**: `try`/`except` is refused, and `raise`
  is a report to the caller, not control flow.
- **Module-level numbers are folded in at transcode time.** Rebinding one
  after `processfunction` has no effect on the compiled kernel.
- **One thread at a time.** A backend's context belongs to the thread that
  called `init`; `launch` holds the interpreter lock until the kernel is
  done. The python backend's `launch` returns when the kernel is done too,
  whatever threads it ran the kernel on.
- **Passing a lambda or a function as a launch argument** is not available
  on current Python versions. Lambdas written inside a kernel are.
- **Per backend.** Metal has no `print`, no recursion and no atomic add on a
  64-bit cell, and needs macOS 15 and an Apple7 GPU (M1 or later). HIP runs
  on Windows with the driver runtime and HIPRTC, and on Linux with ROCm 7.
  Device printf on Linux needs PCIe atomics between the host and the GPU.
  CUDA needs a driver for CUDA 13. The python backend is
  hundreds of times slower than a GPU, and runs Python's semantics rather
  than the generated code's (see [What it does not check](#what-it-does-not-check)).
