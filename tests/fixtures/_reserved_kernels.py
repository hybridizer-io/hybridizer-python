# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Kernels whose Python names a target reserves, one position each.

Python lets a function be called `kernel` or `template`, and a variable
`new`, `half` or `INT_MIN`. The transcoder used to write each name as it is
spelled, so every one of these failed to compile on some target -- and on
Metal, a local named after a <metal_stdlib> macro whose expansion is
parenthesised (INT_MIN, UINT_MAX...) compiled and read back the macro's value:
the wrong result, with no diagnostic. The transcoder now renames each name the
target reserves (TargetDialect.h, IsReservedName) to __hyb_<name>, and nothing
else (transcoder/ReservedNames.h).

CASES is what tests/gpu/reserved_names.py runs and what
tests/source/golden_dump.py records as the group "reserved":

    (label, kernel, arguments, expected)

arguments(n, dtype) gives the launch arguments after the grid; the first is
the array the kernel writes, and expected(n) what it must hold. A kernel is
launched on one block of n threads.
"""

import numpy as np
from numpy.typing import NDArray

from hybridizer import shared, threadIdx

# A C++ keyword as a module-level constant, which the transcoder folds into a
# literal: the name never reaches the generated source.
goto = 2.0


# --- the kernel's own name ---------------------------------------------------

def kernel(n, out):
    """An MSL keyword."""
    i = threadIdx.x
    if i < n:
        out[i] = i + 1.0


def template(n, out):
    """A C++ keyword, on every target."""
    i = threadIdx.x
    if i < n:
        out[i] = i + 2.0


def int2(n, out):
    """A vector type of CUDA, HIP and Metal alike."""
    i = threadIdx.x
    if i < n:
        out[i] = i + 3.0


def INT_MIN(n, out):  # noqa: N802 -- the name is the point
    """A macro of the C library and of <metal_stdlib>."""
    i = threadIdx.x
    if i < n:
        out[i] = i + 4.0


def hybpython(n, out):
    """A macro of the runtime header: hybridizer::python."""
    i = threadIdx.x
    if i < n:
        out[i] = i + 5.0


# --- parameters, typed and untyped ---------------------------------------------

def parameters(n: int, device, this: float, double):
    """device is an MSL address space, this and double C++ keywords."""
    i = threadIdx.x
    if i < n:
        device[i] = this * i + double


def typed_array(n: int, private: NDArray[np.float64]):
    """An annotated array: Metal's single precision refuses it, by its name."""
    i = threadIdx.x
    if i < n:
        private[i] = i * 3.0


# --- locals --------------------------------------------------------------------

def locals_(n, out):
    """INT_MIN and UINT_MAX read back the macro on Metal before the rename;
    half is an MSL type, new a C++ keyword, return_t the generated code's."""
    INT_MIN = threadIdx.x  # noqa: N806
    UINT_MAX = INT_MIN * 1.0  # noqa: N806
    new = UINT_MAX + 1.0
    half = new * 2.0
    return_t = half + 0.0
    if INT_MIN < n:
        out[INT_MIN] = return_t + UINT_MAX


def builtins_(n, out):
    """Locals named after the builtins the transcoder knows: they hid the
    local behind the builtin before (use of undeclared 'builtinfunction')."""
    i = threadIdx.x
    min = i * 1.0  # noqa: A001
    max = min + 1.0  # noqa: A001
    abs = max * 2.0  # noqa: A001
    if i < n:
        out[i] = abs + min


# --- control flow, unpacking, lambdas ------------------------------------------

def flow(n, out):
    """A loop variable, a tuple unpacked, a lambda bound to a reserved name with
    a reserved parameter, and one capturing a reserved local."""
    i = threadIdx.x
    acc = i * 1.0
    for auto in range(3):
        acc += auto
    static, extern = 1.0, 2.0
    operator = lambda volatile: volatile * 2.0  # noqa: E731
    friend = 10.0
    capture = lambda mutable: mutable + friend  # noqa: E731
    if i < n:
        out[i] = operator(acc) + static + extern + capture(goto)


def shared_(n, out):
    """A shared array: its generated companions are volatile__view and
    volatile__cells, which follow the rename."""
    i = threadIdx.x
    volatile = shared(np.float32, 32)
    volatile[i] = i * 1.0
    if i < n:
        out[i] = volatile[i] + 1.0


# --- device functions ------------------------------------------------------------

def vertex(union, delete=2.0):
    """An MSL keyword as a device function, C++ keywords as its parameter, its
    defaulted parameter and its local."""
    signed = union * delete
    return signed


def calls(n, out):
    """delete is matched by its Python name, and left to its default."""
    i = threadIdx.x
    if i < n:
        out[i] = vertex(i * 1.0, delete=3.0) + vertex(1.0)


# --- and a kernel with no reserved name at all -----------------------------------

def plain(n, out):
    i = threadIdx.x
    value = i * 1.0
    if i < n:
        out[i] = value + 1.0


def _one(n, dtype):
    return [n, np.zeros(n, dtype)]


def _parameters(n, dtype):
    return [n, np.zeros(n, dtype), 2.0, 0.5]


CASES = [
    ("kernel named kernel", kernel, _one, lambda n: [i + 1.0 for i in range(n)]),
    ("kernel named template", template, _one, lambda n: [i + 2.0 for i in range(n)]),
    ("kernel named int2", int2, _one, lambda n: [i + 3.0 for i in range(n)]),
    ("kernel named INT_MIN", INT_MIN, _one, lambda n: [i + 4.0 for i in range(n)]),
    ("kernel named hybpython", hybpython, _one, lambda n: [i + 5.0 for i in range(n)]),
    ("parameters", parameters, _parameters, lambda n: [2.0 * i + 0.5 for i in range(n)]),
    ("annotated array parameter", typed_array, _one, lambda n: [3.0 * i for i in range(n)]),
    ("locals", locals_, _one, lambda n: [3.0 * i + 2.0 for i in range(n)]),
    ("locals named after builtins", builtins_, _one, lambda n: [3.0 * i + 2.0 for i in range(n)]),
    ("loop, unpacking and lambdas", flow, _one, lambda n: [2.0 * i + 21.0 for i in range(n)]),
    ("shared array", shared_, _one, lambda n: [i + 1.0 for i in range(n)]),
    ("device function", calls, _one, lambda n: [3.0 * i + 2.0 for i in range(n)]),
    ("no reserved name", plain, _one, lambda n: [i + 1.0 for i in range(n)]),
]
