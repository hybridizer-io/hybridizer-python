# Changelog

## Unreleased

### Added

- The HIP backend runs on Windows x64 with the AMD display driver's HIP
  runtime and HIPRTC from the HIP SDK or AMD's `rocm-sdk-core` wheel.
  Tested on a Radeon 610M (`gfx1036`). On a machine with both NVIDIA and
  AMD GPUs, `hybridizer.init("hip")` selects AMD. CUDA stays first by default.
  The [benchmark tables](samples/README.md#three-loops-against-multicore-numpy)
  include timings for this integrated GPU against multicore NumPy.
- Three samples compare Python loops on the GPU with vectorized NumPy.
  `3.Maths/inventory.py` simulates reorder policies, `4.Finance/backtest.py`
  tests moving-average pairs and `2.Imaging/viewshed.py` maps terrain
  visibility. Their `--benchmark` option compares multicore NumPy with
  mapped, copied and GPU-resident arrays.
- Seven samples whose natural form is a loop with its own control flow per
  element, each timed against NumPy and checked against it:
  `4.Finance/implied_vol.py` (a Newton `while` loop per option),
  `4.Finance/american_binomial.py` (backward induction with early exercise,
  one option per thread), `3.Maths/nbody.py` (all pairs, bodies kept on the
  GPU, `--single`), `2.Imaging/raymarch.py` (ray marching per pixel, device
  functions, `--single`), `1.Simple/kmeans.py` (GPU assignment and NumPy
  update in one `@parallel` function), `3.Maths/sparse_cg.py` (conjugate
  gradients on a CSR matrix, inner loop bounds read from data) and
  `5.Comparisons/numba_cupy.py` (one kernel written for Hybridizer, Numba and
  CuPy; the last two optional).
- `samples/3.Maths/bitcoin.py` replays the search for the nonce of Bitcoin
  block 840,000 offline and checks it on the CPU. `--compare` runs an
  explicit grid-stride kernel, `@parallel` and a direct launch of its
  lowered kernel on the same SHA-256 routine and ranges; `--seconds` sets
  the duration and `--parallel` runs only `@parallel`.
- `@hybridizer.parallel` distributes an independent outer `for i in range(n)`
  across the selected backend. Call the decorated function directly.
  `collapse=2` distributes two perfectly nested loops. The decorator caches
  the compiled kernel and accepts NumPy arrays and device arrays.
  Eleven samples use it, including the scenario cube and heat diffusion.
- `hybridizer.prange` marks one or more loops inside an `@parallel` function.
  Successive loops run in order, as in the softmax sample. Two or three
  perfectly nested loops run as one kernel. The box blur sample distributes
  both axes this way.
- Inner `prange` bounds can depend on outer parallel indices. The covariance
  sample uses a triangular loop to compute each pair of assets once. A 2D
  domain whose inner step is 1 or -1 launches one thread per point, with
  none outside it; other dependent domains run on an enclosing grid.
- `processfunction(f, target="metal", precision="single")`: Python floats as
  native binary32 on Apple GPUs instead of the default software binary64,
  in the kernel and the device functions it calls. Such a kernel takes
  float32 arrays (and integer or boolean ones); a float64 array, a
  `NDArray[numpy.float64]` annotation and float64 shared memory are refused,
  by name. README.md lists what single precision changes without a warning:
  integers through a float past 2**24, a uniform draw reaching 1.0, values
  past 3.4e38, flushed subnormals, `math.isclose`.
- `precision` is accepted on every backend: `None` and `"double"` change
  nothing. `"single"` where it is not implemented yet -- CUDA, HIP, the
  python backend -- warns with `hybridizer.PrecisionWarning`, a public
  `UserWarning` subclass naming the backend, and the kernel runs in double
  precision. A Metal single-precision kernel compiled or launched under CUDA
  or HIP is transcoded again for it, in double, with the same warning; the
  python backend runs it with Python's floats, with the warning. Filter it,
  or make it an error, with `warnings`.
- `In` and `Out`, exported from `hybridizer`, say which way a kernel's array
  parameter goes, as C#'s `[In]` and `[Out]` do: `x: In[NDArray[numpy.float64]]`,
  `y: Out[NDArray[numpy.float64]]`, or a bare `In` / `Out` for an untyped array
  or a list. With `launch(..., arrays="copy")` an `In` array is not copied
  back and an `Out` array is not copied to the device; views of one array
  are sent if one is not `Out` and brought back if one is not `In`. An `In`
  list is not read back. In the default mapped mode nothing is copied, and a
  direction changes no transfer. The kernel dict records the directions as
  `argdirections`, beside `argtypes`.
- Refused when the kernel is transcoded, naming the parameter: a store into
  an `In` parameter in the function that declares it, and `In` or `Out`
  around anything but `NDArray[...]` (`Out[int]`). Refused by `launch`,
  naming its position: an `Out` parameter given a number, a tuple or a
  read-only array.
- `device_array(a, arrays="copy")` makes a `DeviceArray`: `a`'s cells copied
  once to device memory, contiguous, where they stay across launches. It is
  a snapshot on every backend, Metal included. `launch` takes it wherever it
  takes a numpy array, in either `arrays` mode, and moves nothing for it --
  no mapping, no copy in or back, whatever `In` or `Out` say; a typed
  parameter checks its dtype and rank as it does a numpy array's. It has
  `shape`, `dtype`, `ndim`, `nbytes`, `backend` and `device`, `to_host()`
  (a new numpy array), `copy_from(a)` and `free()`, and is released when
  collected. Refused: `arrays="map"`, by name, until it exists; what `launch`
  refuses in an array (an empty axis, a dtype no kernel can hold, a byte
  order that is not native), in the same words; using it after `free()`, or
  under another backend or context than the one it was allocated in (on
  CUDA, after the next `init()`). `_transfer_info()` counts its copies with
  `launch`'s.
- `device_empty(shape, dtype=float)` makes a `DeviceArray` with nothing copied
  into it, as `numpy.empty` makes an array: for one a kernel writes first.
- A fourth backend, `python`, which runs a kernel with no GPU: the kernel's
  Python function is called once per GPU thread, in the interpreter, with
  `threadIdx` and its siblings, `syncthreads()`, `shared()` and
  `atomic_add()` behaving as on a device. Chosen by `init("python")` or
  `HYBRIDIZER_BACKEND=python`, never automatically; `init()`'s refusal when
  no GPU is usable says it exists, `backends()` lists it last and usable,
  `devices()` lists the interpreter. Hundreds of times slower than a GPU; it
  checks the algorithm and its threading, not the generated code
  (docs/architecture.md, "The python backend", lists what it does not check).
  Ctrl-C stops a launch, and the threads running it before `launch` raises,
  but for one busy in a long call into C.
- `hybridizer.python`: `strict` (and `HYBRIDIZER_PYTHON_STRICT`) -- by
  default `processfunction` still refuses what the transcoder refuses, and
  off, a refusal is a `TranscodeWarning` and the kernel runs on the python
  backend only; `order` (`"ascending"`, `"descending"`, `"random"`) and
  `seed`; `free_running`, for real concurrent threads; `only`, to run a
  subset of the threads; `options()`, to set them for a `with` block.
- Under the python backend, `In` and `Out` and `device_array` mean what they
  mean on a device: copied, an input the device would not bring back is a
  copy of its own for the kernel, an `In` list is not read back, `Out` is
  refused where nothing comes back; `device_array` makes a
  `hybridizer.python.DeviceArray`, host memory with the attributes, methods
  and refusals of `hybridizer.DeviceArray`. A GPU backend's device array is
  refused by the python backend's `launch`, and the reverse, by name. What
  differs from a device (an `Out` array's initial contents are seen, no
  transfer is counted) is listed with the rest.
- Under the python backend, an array's cells are read and stored as on a
  device, whichever numpy is installed: a read is the Python float, int or
  bool the device computes with, not numpy's scalar, which numpy 2 adds to a
  Python float in float32; a store converts as C does -- an integer cell
  wraps where numpy raises `OverflowError`, a float32 cell rounds to an
  infinity past its range without numpy's warning -- and so does
  `atomic_add`. The kernel is handed a view of each array; the caller's
  arrays and lists are left as they were.
- `tests/python/python_backend.py`, and a CI job that runs it, the GPU tests
  and the samples under the python backend on Linux, macOS and Windows.
- `entrypoint` in the kernel dict, only for a kernel whose name the target
  reserves: the generated entry point's name, which `launch` looks up.
  `kernelname` stays the Python name; a dict without `entrypoint` is
  launched by `kernelname`, as before.
- `tests/gpu/reserved_names.py`, run in CI under the python backend and in
  the GPU workflow, and a golden group, `reserved`, of the source generated
  for its kernels.
- `samples/3.Maths/heat_diffusion.py`: heat diffusing across a plate for
  2,000 explicit steps, timed three ways: numpy arrays mapped, numpy arrays
  copied, and `device_array`s kept on the GPU, which a second kernel reads
  every 100 steps. The three must agree to the bit, and the sine mode the
  plate starts as has an exact answer to check. It then animates hot discs
  cooling on a plate kept in GPU memory, 48 frames read back at chosen
  steps, into `heat_diffusion.png`, an animated PNG written with the
  standard library. The samples' `Kernel.launch` takes
  `arrays=`.
- A CPU reference on all cores in `heat_diffusion`, `monte_carlo_heat`,
  `asian_monte_carlo` and `scenario_cube`: NumPy in processes on shared
  memory, on threads for the stencil, its setup chosen by measuring on the
  machine. The samples' tables now give each GPU against it.

### Removed

- The `Hyb_Py*` functions the extension exported (`PythonCAPI.cpp`), which
  wrapped CPython macros for a consumer outside this repository. Nothing in
  the repository called them.
- What was left of the Visual Studio project (`stdafx.h`, `stdafx.cpp`,
  `targetver.h`, an empty `DllMain`) and every Python 2.7 code path.
- Python 3.8, which is past end of life and which no CI job ran: the package
  requires Python 3.9 or later.

### Changed

- `init`, `backends`, `devices`, `processfunction`, `compile`, `launch` and
  `device_array` are Python functions wrapping the extension's (`hybridizer._dispatch`),
  which they call with their arguments untouched while the python backend is
  not in use. `init`'s list of known backends and its refusal when no GPU
  can be used name the python backend.
- On the host, `threadIdx.x` and its siblings are descriptors that read as
  before (0, or 1 for `blockDim` and `gridDim`); the generated source is
  unchanged.
- Under the python backend the samples' matrix product runs at 200x200
  (`samples/common.py`, `size`), and `doctor.py` does not count the python
  backend as a GPU.
- The C++ sources of the extension are under `native/`, one folder per part
  (`core`, `ast`, `transcoder`, `runtime`, `backends`, `module`), and every
  `#include` is written from there. nlohmann/json is under `third_party/`.
- C++ files and types that misnamed themselves are renamed after what they
  are: `CUDAPython.cpp` is `module/Module.cpp`, the `Hybridizer` class and
  file are `Transcoder`, `CUDAKernelWriter` is `KernelWriter` and the
  `CUDA*Function` types it assembles are `KernelFunction`, `DeviceFunction`
  and so on (in `KernelFunctions.h`), `InferrenceKind` is `InferenceKind`,
  `HybridPythonWriter.*` is `TranscoderApi.*`, `HybridPythonResult.h` is
  `core/Errors.h`, `hybast.*` is `ast/HybAst.*`, `Runtime/Backends.cpp` is
  `runtime/BackendRegistry.cpp`. On Windows, an error message that names the
  C++ function it came from names it with the new class name. The exported
  `HybridPython_*` C functions keep their names.
- The error stack that collects a failure's breadcrumbs is in
  `core/Errors.h` instead of being a static member of the kernel writer.
- The largest files are split, the code moved unchanged: the bytecode
  disassembler out of `Transcoder.*` into `Disassembler.*`, `Scope` into
  `Scope.h`, `Marshaller.h` into `.h` and `.cpp`, and the module into
  `Module.cpp`, `Compile.cpp`, `Launch.cpp` and `runtime/ModuleCache.*`.
- The tests are grouped by what they need: `tests/native` (a compiler),
  `tests/source` (the built extension), `tests/gpu` (a GPU), `tests/install`
  (the installed package); their helper modules are in `tests/fixtures`.
  `tests/run.sh` is `tests/native/ast_roundtrip.sh`, `tests/run_gpu.sh` is
  `tests/gpu/in_container.sh`. The recorded Metal sources end in `.metal`.
- The Python package and `hybridizer_ast.py` are under `src/`, and
  `build_ext --inplace` puts the binary in `src/hybridizer`. From a checkout,
  `import hybridizer` needs `src` on `PYTHONPATH`; the installed package is
  unchanged.
- `ARCHITECTURE.md` is `docs/architecture.md`.
- Notebook file names have no spaces, and `notebooks/tests` is
  `notebooks/language-reference`.
- A name beginning with `__hyb`, which the generated code's own names use,
  is refused as a kernel's, a parameter's or a local's name, by name.

### Fixed

- pip refused the sdist (`inconsistent version: expected '7.1.0', but metadata
  has '0.2.dev0'`), so a Python with no wheel could not install the package
  at all: building from the sdist recomputed the version without the release
  workflow's environment. The version now comes from the sdist's PKG-INFO.
- No wheel was built for CPython 3.15, so pip fell back to that sdist there.
  Wheels now cover 3.9 to 3.15, and CI runs 3.15.
- A local first bound inside an `if`, `for` or `while` body was declared in
  the C++ block of that binding, though a Python local lives until its
  function returns: `if c: v = 1.0` then `else: v = 2.0`, or a value set in
  a loop and read after it, did not compile, the target compiler naming an
  undeclared identifier. Such a local is now declared ahead of the
  top-level statement it is bound in, and bound where it was; plain,
  tuple-unpacking and annotated assignments alike. A local bound to
  `shared()`, a list or tuple literal or a slice is still declared where it
  is bound, with the memory it refers to.
- `a and b and c` tested `a and b` only: a boolean operation with more than
  two operands kept its first two and dropped the rest without a word, in
  every target. `0 < x and x < w and 0 < y and y < h` bounded x alone, and
  a kernel guarded that way wrote outside its array. Every operand is now
  tested, left to right, short-circuiting as in Python.
- A statement or an expression whose generated code was longer than 1023
  characters -- two dozen arithmetic operations do it -- was cut short, and
  the target compiler refused the unbalanced text; a long `x if c else y`,
  `for` header or device-function signature wrote past the end of a stack
  buffer, and a long `and`/`or` or name overran one. Generated code is now
  built in a buffer that grows to what it holds; the source of every kernel
  that was not affected is unchanged, byte for byte.
- A Python name the target reserves no longer breaks the generated code. A
  kernel called `kernel` or `template`, a parameter `double` or `this`, a
  local `new`, `half` or `min` failed to compile; on Metal a local named
  after a parenthesised `<metal_stdlib>` macro (`INT_MIN`, `UINT_MAX`,
  `CHAR_MIN`, `FLT_MIN_EXP`...) compiled and read back the macro's value, a
  wrong result with no diagnostic. Each such name -- of the kernel, a
  parameter, a local, a loop or unpacking target, a lambda, a device
  function's parameter or local -- is written `__hyb_<name>` in the
  generated source; every other name, and so the source of every kernel
  without one, is unchanged. Messages name it as written. The lists are the
  target dialect's: C++'s keywords and the runtime's names everywhere, the C
  library's for CUDA and HIP, and what Metal's compiler was measured to
  refuse or miscompile.
- A local or a parameter named `min`, `max` or `abs` was read as the
  builtin ("use of undeclared identifier 'builtinfunction'"), and binding a
  lambda to `int` or `float` was refused: renamed, they are ordinary names.
