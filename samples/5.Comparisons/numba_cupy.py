# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The same Mandelbrot kernel written for Hybridizer, Numba and CuPy.

Each pixel iterates z = z * z + c until |z| > 2 or MAXITER steps, so the
work per pixel varies: a loop with its own exit condition, in real
arithmetic, the same in every version. The versions, side by side:

- Hybridizer: `mandelbrot`, the plain pair of loops over rows and columns
  under `@parallel(collapse=2)`. Hybridizer picks the grid.
- Numba, `@cuda.jit`: `mandelbrot_numba`, an explicit kernel. It finds its
  pixel with `cuda.grid(2)`, checks that the pixel is inside the image, and
  is launched on a grid of blocks computed by hand.
- Numba, `@vectorize(target="cuda")`: `escape_numba`, a scalar function of
  one pixel that Numba applies to arrays. No grid to write.
- CuPy, `ElementwiseKernel`: the body of the loop as a CUDA C++ string.
  CuPy computes the index and broadcasts the inputs.
- CuPy, array expressions: `escape_arrays`, the NumPy reference itself,
  given `cupy` instead of `numpy`. CuPy's NumPy-compatible API runs it
  unchanged, one masked array operation per step.

Every result is compared with the NumPy reference, pixel by pixel. The
table gives, for each version, the lines of code of the kernel and of its
launch (blank lines, comments and docstrings not counted), where it can run,
the best of `--repeats` timings, and whether it matches NumPy. A timing
starts from host arrays and ends with the image in a numpy array on the
host, transfers included; compilation and a first launch are outside it.

The line counts are close; what differs is what the lines say. Those of
the Hybridizer version are the loop as it would run on the CPU, plus the
decorator. The explicit Numba kernel spends lines on the thread grid
(`cuda.grid`, the bounds check, the blocks per grid) and on moving the
image to the host. The ElementwiseKernel is written in a second language,
in a string, and compiled when the program runs.

What runs where. Hybridizer runs this source unchanged on NVIDIA (CUDA),
AMD (HIP, on Linux) and Apple Silicon (Metal) GPUs: the same package, whose
Linux wheel holds both the CUDA and the HIP backend.
Numba and CuPy are optional here: when one is not installed or finds no
usable GPU, its rows say so and the Hybridizer result is still checked.
On the facts, as their documentation gives them (December 2026):

- Numba's GPU target is CUDA: NVIDIA GPUs only. It now lives in the
  separate `numba-cuda` package, maintained by NVIDIA; the copy built into
  Numba has been deprecated since 0.61. `pip install numba-cuda[cu12]` or
  `[cu13]` also brings the CUDA toolkit pieces it compiles with (NVVM),
  so no system toolkit is needed. numba-cuda is now in maintenance mode, and
  NVIDIA directs new work to numba-cuda-mlir, with the same `cuda.jit`
  interface. Numba dropped its AMD (ROCm) target in 0.54. Numba's CPU
  target runs anywhere, Macs included, but on the CPU.
- CuPy targets NVIDIA GPUs through CUDA (`cupy-cuda12x`, `cupy-cuda13x`;
  the `[ctk]` extra installs the CUDA toolkit pieces from pip). Its AMD
  (ROCm) support is marked experimental, and since v13.4.0 CuPy publishes
  no ROCm wheels: AMD hosts some, or CuPy is built from source.
- Neither has an Apple GPU target: there is no CUDA on macOS.
- On NVIDIA, they reach further back: with CUDA 12, Numba runs on GPUs of
  compute capability 5.0 and up and on drivers older than R580, where
  Hybridizer needs compute capability 7.5 and R580, the CUDA 13 driver.

On a Mac, then, the Hybridizer row runs on Metal and the others say they
are not available. Where all run, on an NVIDIA GPU, the table shows how
their timings compare on this kernel; it says nothing beyond it. On a Mac a
float is a binary64 done in software, which makes this kernel slower there
than on a GPU with a double unit.

Numba and CuPy run in a child process that does not initialise Hybridizer.
Numba refuses to work while a CUDA context other than the device's primary
one is current, and Hybridizer's CUDA backend creates a context of its own.

The pass criterion: every version that ran must match NumPy, allowing a few
pixels on the boundary of the set where a compiler fused a multiply and an
add (a fused multiply-add rounds once instead of twice, which can change
when a point escapes). An error from Numba or CuPy, at import, compilation
or launch, is shown in its row and does not fail the sample.
"""

import argparse
import ast
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import init, report, show_source  # noqa: E402

from hybridizer import parallel  # noqa: E402

MAXITER = 200
# Pixels allowed to differ from NumPy, as a fraction of the image: see the
# docstring about fused multiply-adds.
TOLERANCE = 1e-4


# ---- Hybridizer: the loops as they would be written for the CPU ------------

@parallel(collapse=2)
def mandelbrot(width: int, height: int, x0: float, y0: float, step: float, img):
    for y in range(height):
        for x in range(width):
            cx = x0 + x * step
            cy = y0 + y * step
            zr = 0.0
            zi = 0.0
            n = 0
            while n < MAXITER and zr * zr + zi * zi <= 4.0:
                zr, zi = zr * zr - zi * zi + cx, 2.0 * zr * zi + cy
                n += 1
            img[y, x] = n


def run_hybridizer(width, height, x0, y0, step):
    img = numpy.empty((height, width), dtype=numpy.int32)
    mandelbrot(width, height, x0, y0, step, img)
    return img


# ---- Numba: an explicit CUDA kernel, and a CUDA ufunc ---------------------
# Built inside a function, so that this file imports without Numba.

def numba_kernels():
    from numba import cuda, vectorize

    @cuda.jit
    def mandelbrot_numba(x0, y0, step, img):
        x, y = cuda.grid(2)
        if y < img.shape[0] and x < img.shape[1]:
            cx = x0 + x * step
            cy = y0 + y * step
            zr = 0.0
            zi = 0.0
            n = 0
            while n < MAXITER and zr * zr + zi * zi <= 4.0:
                zr, zi = zr * zr - zi * zi + cx, 2.0 * zr * zi + cy
                n += 1
            img[y, x] = n

    @vectorize(["int32(float64, float64)"], target="cuda")
    def escape_numba(cx, cy):
        zr = 0.0
        zi = 0.0
        n = 0
        while n < MAXITER and zr * zr + zi * zi <= 4.0:
            zr, zi = zr * zr - zi * zi + cx, 2.0 * zr * zi + cy
            n += 1
        return n

    return cuda, mandelbrot_numba, escape_numba


def run_numba_jit(width, height, x0, y0, step):
    threads = (16, 16)
    blocks = ((width + threads[0] - 1) // threads[0], (height + threads[1] - 1) // threads[1])
    img = numba_cuda.device_array((height, width), dtype=numpy.int32)
    mandelbrot_numba[blocks, threads](x0, y0, step, img)
    return img.copy_to_host()


def run_numba_vectorize(width, height, x0, y0, step):
    cx = x0 + numpy.arange(width) * step
    cy = y0 + numpy.arange(height) * step
    return escape_numba(cx[None, :], cy[:, None])


# ---- CuPy: the loop body in CUDA C++, and NumPy's code on the GPU ----------

def cupy_kernel():
    return cupy.ElementwiseKernel(
        "float64 cx, float64 cy, int32 maxiter", "int32 n",
        """
        double zr = 0.0, zi = 0.0, t;
        n = 0;
        while (n < maxiter && zr * zr + zi * zi <= 4.0) {
            t = zr * zr - zi * zi + cx;
            zi = 2.0 * zr * zi + cy;
            zr = t;
            n++;
        }
        """, "mandelbrot_cupy")


def run_cupy_elementwise(width, height, x0, y0, step):
    cx = x0 + cupy.arange(width) * step
    cy = y0 + cupy.arange(height) * step
    return mandelbrot_cupy(cx[None, :], cy[:, None], MAXITER).get()


def escape_arrays(xp, width, height, x0, y0, step):
    """The NumPy reference: every pixel at once, a mask for those still
    iterating. xp is numpy or cupy."""
    cx = (x0 + xp.arange(width) * step)[None, :]
    cy = (y0 + xp.arange(height) * step)[:, None]
    zr = xp.zeros((height, width))
    zi = xp.zeros((height, width))
    n = xp.full((height, width), MAXITER, dtype=xp.int32)
    active = xp.ones((height, width), dtype=bool)
    for k in range(MAXITER):
        escaped = active & (zr * zr + zi * zi > 4.0)
        n[escaped] = k
        active &= ~escaped
        zr, zi = (xp.where(active, zr * zr - zi * zi + cx, zr),
                  xp.where(active, 2.0 * zr * zi + cy, zi))
    return n


def run_cupy_arrays(width, height, x0, y0, step):
    return escape_arrays(cupy, width, height, x0, y0, step).get()


def run_numpy(width, height, x0, y0, step):
    return escape_arrays(numpy, width, height, x0, y0, step)


# ---- What is available on this machine ------------------------------------

numba_cuda = mandelbrot_numba = escape_numba = cupy = mandelbrot_cupy = None


def first_line(error):
    text = (str(error).strip().splitlines() or [""])[0]
    text = "%s: %s" % (type(error).__name__, text) if text else type(error).__name__
    return text if len(text) <= 110 else text[:107] + "..."


def load_numba():
    """None if Numba's CUDA target can be used here, else why not."""
    global numba_cuda, mandelbrot_numba, escape_numba
    try:
        import numba  # noqa: F401
    except ImportError:
        return "Numba is not installed"
    except Exception as error:
        return first_line(error)
    try:
        numba_cuda, mandelbrot_numba, escape_numba = numba_kernels()
        if not numba_cuda.is_available():
            numba_cuda.current_context()      # raises, saying why
            return "no CUDA GPU"
    except Exception as error:
        return first_line(error)
    return None


def load_cupy():
    """None if CuPy can be used here, else why not."""
    global cupy, mandelbrot_cupy
    try:
        import cupy as module
    except ImportError:
        return "CuPy is not installed"
    except Exception as error:
        return first_line(error)
    try:
        if module.cuda.runtime.getDeviceCount() == 0:
            return "no GPU"
        cupy = module
        mandelbrot_cupy = cupy_kernel()
    except Exception as error:
        return first_line(error)
    return None


def measure_others(frame, repeats):
    """Numba's and CuPy's versions, by name: (image, seconds), or why they
    could not run here. Errors from Numba or CuPy, at import, compilation or
    launch, count as "not available", not as a failure of this sample."""
    reasons = {"Numba": load_numba(), "CuPy": load_cupy()}
    results = {}
    for name, _, launch, _ in VERSIONS:
        reason = reasons.get(name.split()[0], "")
        if reason == "":
            continue                          # not Numba nor CuPy
        if reason is None:
            try:
                results[name] = best_time(globals()[launch], repeats, True, *frame)
                continue
            except Exception as error:
                reason = first_line(error)
        results[name] = "not available on this machine (%s)" % reason
    return results


def other_libraries(frame, repeats):
    """measure_others, in a child process when Numba or CuPy is installed.

    Numba refuses to run while a CUDA context other than the device's primary
    one is current on the thread ("Numba cannot operate on non-primary CUDA
    context"), and Hybridizer's CUDA backend creates a context of its own.
    The child never initialises Hybridizer, so Numba and CuPy run there on the
    primary context, as they would in a program of their own."""
    if not any(importlib.util.find_spec(module) for module in ("numba", "cupy")):
        return measure_others(frame, repeats)       # nothing to import: no GPU touched
    try:
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            return pool.submit(measure_others, frame, repeats).result()
    except Exception as error:                      # the child crashed
        return {name: "not available on this machine (%s)" % first_line(error)
                for name, _, _, _ in VERSIONS if name.split()[0] in ("Numba", "CuPy")}


# ---- Lines of code, read from this file -------------------------------------

def code_lines(*names):
    """Lines of the named functions in this file, decorators and def line
    included; blank lines, comments and docstrings are not counted."""
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        source = f.read()
    lines = source.splitlines()
    total = 0
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            first = min([d.lineno for d in node.decorator_list] + [node.lineno])
            doc = node.body[0]
            skip = ()
            if (isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant)
                    and isinstance(doc.value.value, str)):
                skip = range(doc.lineno, doc.end_lineno + 1)
            for number in range(first, node.end_lineno + 1):
                text = lines[number - 1].strip()
                if text and not text.startswith(("#", "//")) and number not in skip:
                    total += 1
    return total


# (name, kernel functions, launch function, where it can run)
VERSIONS = [
    ("Hybridizer @parallel", ("mandelbrot",), "run_hybridizer",
     "NVIDIA, AMD, Apple"),
    ("Numba @cuda.jit", ("mandelbrot_numba",), "run_numba_jit",
     "NVIDIA"),
    ("Numba @vectorize cuda", ("escape_numba",), "run_numba_vectorize",
     "NVIDIA"),
    ("CuPy ElementwiseKernel", ("cupy_kernel",), "run_cupy_elementwise",
     "NVIDIA; AMD experimental"),
    ("CuPy array expressions", ("escape_arrays",), "run_cupy_arrays",
     "NVIDIA; AMD experimental"),
    ("NumPy (CPU reference)", ("escape_arrays",), "run_numpy",
     "CPU"),
]


def best_time(run, repeats, warm_up, *args):
    """The result of run(*args) and the shortest of `repeats` timings, after
    a first call that compiles and loads the kernel."""
    if warm_up:
        run(*args)
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        result = run(*args)
        best = min(best, time.perf_counter() - start)
    return result, best


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--width", type=positive_int,
                        help="image width in pixels (default: 1024, 64 in the python backend)")
    parser.add_argument("--height", type=positive_int,
                        help="image height in pixels (default: 768, 48 in the python backend)")
    parser.add_argument("--repeats", type=positive_int,
                        help="timed runs per version, the best is kept "
                             "(default: 5, 1 in the python backend)")
    parser.add_argument("--source", action="store_true", help="print the generated kernel source")
    args = parser.parse_args()

    backend = init()
    emulated = backend == "python"
    width = args.width or (64 if emulated else 1024)
    height = args.height or (48 if emulated else 768)
    repeats = args.repeats or (1 if emulated else 5)
    step = 3.0 / width
    x0, y0 = -2.1, -height * step / 2
    frame = (width, height, x0, y0, step)

    expected, numpy_seconds = best_time(run_numpy, 1, False, *frame)
    mandelbrot.prepare()
    hybridizer_result = best_time(run_hybridizer, repeats, not emulated, *frame)
    others = other_libraries(frame, repeats)

    rows, ran, missing, ok = [], [], [], True
    for name, kernels, launch, where in VERSIONS:
        library = name.split()[0]
        lines = "%d + %d" % (code_lines(*kernels), code_lines(launch))
        if library == "Hybridizer":
            where += " (here: %s)" % backend
            img, seconds = hybridizer_result
        elif library == "NumPy":
            img, seconds = expected, numpy_seconds
        elif isinstance(others[name], str):
            rows.append((name, lines, where, "-", others[name]))
            if library not in missing:
                missing.append(library)
            continue
        else:
            img, seconds = others[name]
        wrong = int(numpy.count_nonzero(img != expected))
        ok = ok and img.shape == expected.shape and wrong <= TOLERANCE * img.size
        if library == "NumPy":
            verdict = "the reference"
        elif wrong == 0:
            verdict = "matches NumPy"
        else:
            verdict = "%d pixels differ from NumPy" % wrong
        rows.append((name, lines, where, "%.2f ms" % (seconds * 1e3), verdict))
        if library != "NumPy":
            ran.append("%s %.2f ms%s" % (name, seconds * 1e3,
                                         "" if wrong == 0 else " (%d px differ)" % wrong))

    header = ("version", "lines (kernel + launch)", "runs on", "time", "result")
    widths = [max(len(str(row[i])) for row in rows + [header]) for i in range(4)]
    print("Mandelbrot %dx%d, %d iterations at most, best of %d" % (width, height, MAXITER, repeats))
    for row in [header] + rows:
        print("  ".join(str(cell).ljust(w) for cell, w in zip(row, widths)) + "  " + row[4])
    print()
    report("numba_cupy", ok, "%dx%d on %s: %s%s" % (
        width, height, backend, ", ".join(ran),
        "; %s not available here" % " and ".join(missing) if missing else ""))
    show_source(mandelbrot)


if __name__ == "__main__":
    main()
