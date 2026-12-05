# Changelog

## Unreleased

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
- The tests are grouped by what they need: `tests/native` (a compiler),
  `tests/source` (the built extension), `tests/gpu` (a GPU), `tests/install`
  (the installed package); their helper modules are in `tests/fixtures`.
  `tests/run.sh` is `tests/native/ast_roundtrip.sh`, `tests/run_gpu.sh` is
  `tests/gpu/in_container.sh`. The recorded Metal sources end in `.metal`.
- `ARCHITECTURE.md` is `docs/architecture.md`, and the design notes are in
  `docs/design/`.
- Notebook file names have no spaces, and `notebooks/tests` is
  `notebooks/language-reference`.
