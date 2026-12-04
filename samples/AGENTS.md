# Instructions for coding agents

These samples run Python functions as CUDA kernels through `hybridizer`. They
need an NVIDIA GPU and driver (R580+); nothing else has to be installed by
hand.

## Set up and check

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python doctor.py                # exit 0 and "Ready." = the machine works
python run_all.py               # exit 0 and "N of N samples passed" = all good
```

If `doctor.py` reports `[FAIL]` on the GPU or the driver, stop and report it:
that cannot be fixed from Python. Its `To fix:` line says what to do.

## Layout

- `N.Topic/*.py` -- one sample per file, standalone, run as `python <file>`.
  Each prints one line, `<name> ok <details>` or `<name> FAILED <details>`,
  and exits non-zero on failure. `--cuda` also prints the generated CUDA.
- `common.py` -- `Kernel(func)` compiles a function once;
  `.launch(grid, block, args)` runs it and returns the elapsed seconds.
- `run_all.py` runs every sample, each in its own process.
- `doctor.py` checks the machine.

## Writing a kernel

Follow `README.md`, sections "Writing your own kernel" and "Things worth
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
`print(hc["source"])` after it shows the generated CUDA.

## Do not

- Do not work around a hybridizer bug inside a sample: fix it in the
  package, one directory up, with a test in `tests/`.
- Do not install a CUDA toolkit to fix an import error before trying
  `pip install -r requirements.txt` again; NVRTC comes from pip.
