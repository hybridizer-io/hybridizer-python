# Instructions for coding agents

These samples run Python functions as GPU kernels through `hybridizer`, on
whichever GPU the machine has: NVIDIA (CUDA; driver R580+), AMD on Linux
(HIP; ROCm 7) or Apple Silicon on macOS 15+ (Metal). Nothing else has to be
installed by hand. The GPU is chosen automatically; `HYBRIDIZER_BACKEND`
(`cuda`, `hip`, `metal`) and `HYBRIDIZER_DEVICE` (an index) choose another.
`HYBRIDIZER_BACKEND=python` runs the kernels on the CPU, in the interpreter,
hundreds of times slower: for a machine with no GPU, or to debug a kernel
with pdb. It is never chosen automatically.

## Set up and check

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python doctor.py                # exit 0 and "Ready." = the machine works
python run_all.py               # exit 0 and "N of N samples passed" = all good;
                                # "1 skipped on this backend" on a Mac is expected
```

If `doctor.py` reports `[FAIL]` on the GPU or its runtime, stop and report it:
that cannot be fixed from Python. Its `To fix:` line says what to do, and its
`backend` and `GPU` lines say what was found.

## Layout

- `N.Topic/*.py` -- one sample per file, standalone, run as `python <file>`.
  Each prints one line, `<name> ok <details>` or `<name> FAILED <details>`,
  and exits non-zero on failure, or `<name> skipped <why>` (exit 77) where the
  GPU cannot run it. `--source` also prints the source generated for the GPU.
- Use `@parallel` for one independent outer `for i in range(n)` or
  `@parallel(collapse=2)` for two independent nested loops. Pass each
  bound as a parameter. For host setup or a return value, use `@parallel`
  and mark each independent loop with `prange`. Nest two or three
  `prange` loops directly for rectangular or triangular grids. Inner
  bounds can be affine expressions of outer indices. Pass results between
  successive loops in arrays. Call the function directly. Use
  `.prepare()` before a benchmark to exclude compilation.
- `common.py` supplies `Kernel(func)` for the two samples that need shared
  memory and barriers. Its `.launch(grid, block, args)` returns elapsed seconds.
- `run_all.py` runs every sample, each in its own process.
- `doctor.py` checks the machine.

## Writing a kernel

Follow `README.md`, sections "Parallel loops", "Writing your own kernel" and "Things worth
knowing". The rules that matter most:

- Import `threadIdx` and everything else a kernel uses at the top of the
  module: a kernel sees module-level names, not a function's locals.
- Annotate scalar parameters you compute with: `n: int`, `r: float`.
- Annotate arrays in a kernel that computes: `a: NDArray[numpy.float64]`,
  from `numpy.typing`. Optional, and about twice as fast where it matters.
- Array indices must be integers: `a[i // 2]`, not `a[i / 2]`.
- `shared(dtype, N)` needs a literal `N`; `syncthreads()` must not sit inside
  an `if` that depends on the thread index.
- A kernel returns nothing and writes into numpy arrays.

Compile errors come from `hybridizer.processfunction` and name the construct;
`print(hc["source"])` after it shows the source generated for the GPU (CUDA,
HIP or Metal). Write kernels that do not depend on one: the same Python runs
on all three.

## Do not

- Do not work around a hybridizer bug inside a sample: fix it in the
  package, one directory up, with a test in `tests/`.
- Do not install a GPU toolkit to fix an import error before trying
  `pip install -r requirements.txt` again; on NVIDIA, NVRTC comes from pip.
- Do not assume CUDA: no `hybridizer.cuda` in a sample, no CUDA names in a
  kernel, and on a Mac no `print`, recursion or 64-bit atomics.
