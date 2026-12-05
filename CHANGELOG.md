# Changelog

## Unreleased

### Added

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

### Removed

- The `Hyb_Py*` functions the extension exported (`PythonCAPI.cpp`), which
  wrapped CPython macros for a consumer outside this repository. Nothing in
  the repository called them.
- What was left of the Visual Studio project (`stdafx.h`, `stdafx.cpp`,
  `targetver.h`, an empty `DllMain`) and every Python 2.7 code path. The
  package requires Python 3.8 or later.

### Changed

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
- `ARCHITECTURE.md` is `docs/architecture.md`, and the design notes are in
  `docs/design/`.
- Notebook file names have no spaces, and `notebooks/tests` is
  `notebooks/language-reference`.
