# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Coverage matrix for the source front-end, measured rather than claimed.

One tiny kernel per Python language feature, each run through the whole
pipeline (processfunction -> cudajitcode -> ptxlinkcode -> launch) with its
result checked against a value computed here. Every case records whether it
is known to work; the script fails if reality and the record disagree, in
either direction. So this is at once the regression gate and the honest
answer to "how much Python does this actually take".

A case marked works=False is not a bug report -- most are features nobody has
written yet. What matters is the stage each one dies at and the message, both
printed, because they group: one missing template definition or one absent
builtin accounts for many rows at a time.

Needs a CUDA device and the built extension on sys.path:

    ./tests/gpu/in_container.sh --coverage

Pass --dump <text> to also print the CUDA generated for every case whose
label contains <text>, which is how you tell a codegen bug from a missing
runtime template.
"""
import math
import os
import sys
import traceback
from math import pi
from math import sqrt as root

import numpy
import numpy as np
import numpy.typing as npt
from numpy.typing import NDArray

import hybridizer

from hybridizer import atomic_add, intrinsic, intrinsic_type, shared, syncthreads, threadIdx

# Device functions written in modules of their own, in tests/fixtures. See
# _device_functions.py and _device_inner.py: what matters is the names those
# modules have and this one does not. `scale` is imported here from the inner
# module on purpose, and _device_functions has a different function of that name.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "fixtures"))
from _device_functions import both_scales, by_mid_factor, from_inner
from _device_functions import hypot2, ring, twice
from _device_inner import scale

# Every math expectation below is computed by CPython's own math module rather
# than written out as digits: what is being tested is that the kernel agrees
# with the interpreter, so the interpreter is what the kernel is compared to.
# `pi` and `root` are imported by name on purpose -- the `from math import`
# spelling reaches the transcoder as a bare global, by a different path from
# math.sqrt, and one case below shadows `pi` with a local to check that a local
# still wins.

# ---------------------------------------------------------------------------
# intrinsics
# ---------------------------------------------------------------------------
#
# Four intrinsic classes used to be written out here, byte for byte the same
# as the four in gpu_endtoend.py, and not one case ever used them. They come
# from hybridizer now, which is the module a user imports.


# A user's own intrinsic, declared through the shipped decorator rather than by
# setting the two attributes it sets -- which is the part nothing documented
# and which segfaulted the interpreter when only one of them was set.
@intrinsic("__threadfence", returns=None)
def threadfence():
    return None


# An intrinsic declared with only the attribute whose name says what it is
# for. This is what crashed.
class half_declared_intrinsic(object):
    __hybrid_cuda__intrinsic_function__ = "__syncthreads"


# ---------------------------------------------------------------------------
# the cases. each kernel takes (out) and writes what it computed.
# expected is the list of leading values of out.
# ---------------------------------------------------------------------------

CASES = []

# Read by the cases below: a kernel may read a module-level constant, and one
# case shadows this one with a local of the same name.
MODULE_CONST = 7.0
MODULE_N = 3
MODULE_FLAG = True
MODULE_LIST = [1.0, 2.0]
MODULE_INF = float("inf")


def case(label, expected, works=False, shape=None, dtype=None, view=None,
         refused=None, may_fail=None):
    """Register a kernel. `works` is the recorded state, not an assertion of
    what ought to happen: flip it in the same commit that changes reality.

    `refused` is for a kernel that is wrong Python, where refusing it is the
    right answer: the record then matches only if the transcoder refuses it,
    with this text in the message. works=False could not say that -- it is
    satisfied by any failure at any stage, including a crash at launch that
    takes the CUDA context, and every case after it, down with it.

    `shape` gives the output array a shape of its own, for the cases that
    subscript more than one axis; `expected` is then compared against the
    flattened array. The default is a one-axis array of N.

    `dtype` gives it an element type of its own; the default is float64. The
    expectation for such a case is computed through numpy's own scalar type,
    because what is being checked is that the kernel agrees with numpy -- a
    float32 cell holding 0.1 is 0.10000000149011612, and saying 0.1 would be
    checking the wrong thing.

    `view` is a function from the array the harness allocates to the array the
    kernel is actually handed, for the cases where that is a non-contiguous
    view of it -- a[::2], a.T, a column. `expected` is then compared against
    the view, which is what makes such a case a real test: a kernel that
    ignored the strides would write the first cells of the base array, and the
    view would read somewhere else."""
    def wrap(fn):
        # A case that cannot fail is worse than no case: it reports ok for
        # ever and proves nothing. One of these did -- "a device function
        # that uses its own module's imports" passed against the transcoder
        # from before the commit it was written for, because its premise about
        # what this file imports was wrong. That one needed reading. These two
        # do not, so they are refused here rather than left to be noticed.
        #
        # all([]) is True, so an empty expected list verifies nothing. And
        # run_case zips expected against the array, so values past its end are
        # dropped in silence.
        if not expected:
            raise AssertionError(
                "case %r has nothing expected, so it cannot fail" % label)
        if shape is None:
            cells = N
        elif isinstance(shape, int):
            cells = shape
        else:
            cells = _product(shape)
        if len(expected) > cells:
            raise AssertionError(
                "case %r expects %d values from an array of %d; the rest "
                "would be dropped without being checked"
                % (label, len(expected), cells))
        CASES.append((label, fn, expected, works, shape, dtype, view, refused, may_fail))
        return fn
    return wrap


# How many cells an output array has by default. Up here rather than beside
# the rest of the harness at the bottom, because case() reads it while the
# decorators run -- which is before anything down there exists.
N = 8


def _product(shape):
    """How many cells a shape holds. math.prod is 3.8+, and this file runs on
    3.8 through 3.14, so it is written out."""
    n = 1
    for axis in shape:
        n *= axis
    return n


def fill_for(dtype):
    """What to prefill an output array with. -999 marks a cell the kernel never
    wrote; an unsigned or boolean array cannot hold it, and int8 cannot either.
    Clamped rather than left to numpy, which wraps it on 1.x and raises on 2.x."""
    d = numpy.dtype(dtype)
    if d.kind == "f":
        return -999.0
    if d.kind == "i":
        return max(-999, int(numpy.iinfo(d).min))
    return 0


# --- statements ------------------------------------------------------------

@case("assign + augassign + - * /", [7.0, 3.0, 10.0, 2.5], works=True)
def k_assign(out):
    a = 5.0
    a += 2.0
    out[0] = a
    a -= 4.0
    out[1] = a
    a *= 10.0 / 3.0
    out[2] = a
    a /= 4.0
    out[3] = a


@case("augassign // % ** << >> | ^ &", [3.0, 1.0, 1024.0, 16.0, 4.0, 10.0, 11.0, 2.0],
      works=True)
def k_augassign_rest(out):
    # Six of these named functors the runtime did not define, so none of them
    # compiled; //= never compiled either, and %= kept C++'s sign rule.
    a = 7
    a //= 2
    out[0] = a
    b = 7
    b %= 2
    out[1] = b
    c = 2
    c **= 10
    out[2] = c
    d = 1
    d <<= 4
    out[3] = d
    e = 16
    e >>= 2
    out[4] = e
    f = 2
    f |= 8
    out[5] = f
    g = 10
    g ^= 1
    out[6] = g
    h = 6
    h &= 3
    out[7] = h


@case("augassign // and % with negative operands", [-3.0, 2.0, -3.0, -2.0],
      works=True)
def k_augassign_negative(out):
    # Python floors toward minus infinity and takes the divisor's sign; C++
    # truncates and takes the dividend's. a //= b used to disagree with a // b.
    a = -7
    a //= 3
    out[0] = a
    b = -7
    b %= 3
    out[1] = b
    c = 7
    c //= -3
    out[2] = c
    d = 7
    d %= -3
    out[3] = d


@case("augassign %= on a float", [1.0], works=True)
def k_augassign_fmod(out):
    # t %= u does not compile for floating point at all.
    a = 5.0
    a %= 2.0
    out[0] = a


@case("augassign from a numpy read", [7.0], works=True)
def k_augassign_thing(out):
    # out[0] comes out as a thing and s is a double, so `s += out[0]` applied
    # in place was ill-formed.
    out[0] = 3.0
    s = 0.0
    s += out[0]
    s += 4.0
    out[0] = s


@case("augassign into a subscript", [5.0, 9.0], works=True)
def k_augassign_subscript(out):
    out[0] = 2.0
    out[0] += 3.0
    out[1] = 4.0
    out[1] += out[0]


@case("while", [10.0], works=True)
def k_while(out):
    i = 0
    s = 0.0
    while i < 5:
        s += 2.0
        i += 1
    out[0] = s


@case("if / elif / else", [1.0, 2.0, 3.0], works=True)
def k_if(out):
    i = 0
    while i < 3:
        if i == 0:
            out[i] = 1.0
        elif i == 1:
            out[i] = 2.0
        else:
            out[i] = 3.0
        i += 1


# A Python local lives until its function returns, wherever it was first
# bound. Each of these was declared in the C++ block of its first binding, and
# the next branch, or the line after the loop, did not compile.
@case("a local first bound in every branch of an if, read after it", [1.0, 2.0, 3.0], works=True)
def k_if_binds(out):
    i = 0
    while i < 3:
        if i == 0:
            v = 1.0
        elif i == 1:
            v = 2.0
        else:
            v = 3.0
        out[i] = v
        i += 1


@case("a local first bound in a loop, read after it", [4.0], works=True)
def k_loop_binds(out):
    for i in range(4):
        last = i + 1.0
    out[0] = last


@case("tuple-unpacked and annotated locals first bound in a branch", [1.0, 2.0, 3.0], works=True)
def k_branch_binds_forms(out):
    i = 0
    if i == 0:
        a, b = 1.0, 2.0
        c: int = 3
    else:
        a, b = 0.0, 0.0
        c = 0
    out[0] = a
    out[1] = b
    out[2] = c


@case("for over range(n)", [6.0], works=True)
def k_for(out):
    s = 0.0
    for i in range(4):
        s += 1.5
    out[0] = s


@case("for over range(a, b)", [3.0], works=True)
def k_for2(out):
    s = 0.0
    for i in range(2, 5):
        s += 1.0
    out[0] = s


@case("for over range(a, b, step)", [3.0], works=True)
def k_for3(out):
    s = 0.0
    for i in range(0, 6, 2):
        s += 1.0
    out[0] = s


@case("break", [3.0], works=True)
def k_break(out):
    s = 0.0
    i = 0
    while i < 100:
        if i == 3:
            break
        s += 1.0
        i += 1
    out[0] = s


@case("continue", [4.0], works=True)
def k_continue(out):
    s = 0.0
    i = 0
    while i < 5:
        i += 1
        if i == 3:
            continue
        s += 1.0
    out[0] = s


@case("break inside for", [3.0], works=True)
def k_break_for(out):
    s = 0.0
    for i in range(100):
        if i == 3:
            break
        s += 1.0
    out[0] = s


# If a for loop ever emitted its step at the end of the body instead of in
# the header, this is the case that would hang or come out wrong.
@case("continue inside for", [4.0], works=True)
def k_continue_for(out):
    s = 0.0
    for i in range(5):
        if i == 2:
            continue
        s += 1.0
    out[0] = s


@case("bare annotation then assign (x: int)", [7.0], works=True)
def k_annassign_bare(out):
    x: int
    x = 7
    out[0] = x


@case("pass", [1.0], works=True)
def k_pass(out):
    if 1 < 2:
        pass
    out[0] = 1.0


@case("assert", [1.0], works=True)
def k_assert(out):
    assert 1 < 2
    out[0] = 1.0


@case("annotated assign (x: int = 1)", [1.0], works=True)
def k_annassign(out):
    x: int = 1
    out[0] = x


@case("tuple unpacking (a, b = ...)", [1.0, 2.0], works=True)
def k_unpack(out):
    a, b = 1.0, 2.0
    out[0] = a
    out[1] = b


# The one that proves the right-hand side is evaluated before anything is
# bound. Assigning straight through would give 2.0, 2.0.
@case("tuple unpacking swaps (a, b = b, a)", [2.0, 1.0], works=True)
def k_unpack_swap(out):
    a = 1.0
    b = 2.0
    a, b = b, a
    out[0] = a
    out[1] = b


@case("accumulate a numpy read into a float", [7.0], works=True)
def k_rebind(out):
    # A name's C++ type is fixed at its first binding, and out[0] comes out as
    # a thing, so the second assignment has to convert rather than fail.
    out[0] = 3.0
    s = 0.0
    s = s + out[0]
    s = s + 4.0
    out[0] = s


@case("del", [1.0])
def k_del(out):
    x = 1.0
    out[0] = x
    del x


@case("with", [1.0])
def k_with(out):
    with out:
        out[0] = 1.0


@case("try / except", [1.0])
def k_try(out):
    try:
        out[0] = 1.0
    except Exception:
        out[0] = 2.0


@case("raise on a path that is not taken", [1.0], works=True)
def k_raise(out):
    # Left unreached, because this matrix compares what a kernel wrote and a
    # raise that fires is an exception from launch -- which gpu_endtoend.py
    # checks, type, message and line. It used to be a trap, and one that fired
    # here took the CUDA context down and ended the run.
    if 1 < 0:
        raise ValueError()
    out[0] = 1.0


@case("global", [1.0])
def k_global(out):
    global _unused
    out[0] = 1.0


# --- literals --------------------------------------------------------------


@case("an integer literal above 2**31", [3000000000.0, 1000000000001.0], works=True)
def k_big_int_literal(out):
    # Read into an int and printed with %d, these arrived as -1294967296 and
    # -727150591: the low 32 bits of each, with no diagnostic.
    a = 3000000000
    out[0] = a
    b = 1000000000001
    out[1] = b


@case("an integer literal past 2**63", [1.0])
def k_huge_int_literal(out):
    # Python's integers are arbitrary precision, so there is no answer to give.
    # It used to go through as -1.
    a = 18446744073709551616
    out[0] = a


@case("a float literal to full precision", [3.141592653589793], works=True)
def k_precise_float_literal(out):
    # Printed with %lf, which stops six digits after the point, this reached
    # the kernel as 3.141593.
    out[0] = 3.141592653589793


@case("a local that shadows a module-level global", [3.0], works=True)
def k_local_shadows_global(out):
    # MODULE_CONST is 7.0 at the top of this file. An assignment inside a
    # function binds a local in Python, so this is 3.0 -- but the declaration
    # was skipped because the name was known at module level, and NVRTC
    # reported an undefined identifier.
    MODULE_CONST = 3.0
    out[0] = MODULE_CONST


@case("read a module-level float", [7.0], works=True)
def k_read_module_global(out):
    # The writer has always given this name a type and never a definition, so
    # it used to reach NVRTC as an undefined identifier carrying the user's own
    # variable name.
    out[0] = MODULE_CONST


@case("a float literal Python reads as infinity", [1.0, 1.0], works=True)
def k_float_literal_inf(out):
    # 1e999 is inf to Python. It was exported as the JSON text Infinity, which
    # is not JSON, and the kernel was refused before anything looked at it.
    # Compared rather than stored: the harness subtracts what it got from what
    # it expected, and inf - inf is nan.
    if 1e999 > 1.0e308:
        out[0] = 1.0
    if -1e999 < -1.0e308:
        out[1] = 1.0


@case("read a module-level infinity", [1.0], works=True)
def k_read_module_inf(out):
    # Folded in as its repr, this was the identifier `inf` in the C++.
    if MODULE_INF > 1.0e308:
        out[0] = 1.0


@case("read a module-level int", [3.0, 6.0], works=True)
def k_read_module_int(out):
    out[0] = MODULE_N
    out[1] = MODULE_N * 2


@case("read a module-level bool", [1.0], works=True)
def k_read_module_bool(out):
    # In Python a bool is an int, so folding True as 1 would be the right
    # number with the wrong type.
    if MODULE_FLAG:
        out[0] = 1.0


@case("a module-level constant as a loop bound", [3.0], works=True)
def k_module_loop_bound(out):
    s = 0.0
    for _ in range(MODULE_N):
        s = s + 1.0
    out[0] = s


@case("a module-level global that is not a number", [1.0])
def k_read_module_list(out):
    # Only a number can be folded. Saying what the name is bound to, and to
    # pass it as an argument instead, is what this replaces an NVRTC error
    # about an undefined identifier with.
    out[0] = MODULE_LIST[0]


# --- expressions -----------------------------------------------------------

@case("// floor division", [2.0], works=True)
def k_floordiv(out):
    out[0] = 7 // 3


@case("% modulo", [1.0], works=True)
def k_mod(out):
    out[0] = 7 % 3


@case("** power", [8.0], works=True)
def k_pow(out):
    out[0] = 2.0 ** 3


# Python floors toward negative infinity and its % takes the sign of the
# divisor; C++ truncates toward zero and its % takes the sign of the
# dividend. These four disagree between the two languages.
@case("// and % with negative operands", [-3.0, 2.0, -3.0, -2.0], works=True)
def k_divmod_negative(out):
    out[0] = -7 // 3
    out[1] = -7 % 3
    out[2] = 7 // -3
    out[3] = 7 % -3


@case("% on floats", [2.0, -3.0], works=True)
def k_mod_float(out):
    out[0] = -7.0 % 3.0
    out[1] = -7.0 // 3.0


@case("comparisons", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], works=True)
def k_cmp(out):
    if 1 < 2:
        out[0] = 1.0
    if 2 <= 2:
        out[1] = 1.0
    if 3 > 2:
        out[2] = 1.0
    if 3 >= 3:
        out[3] = 1.0
    if 1 == 1:
        out[4] = 1.0
    if 1 != 2:
        out[5] = 1.0


@case("chained comparison (a < b < c)", [1.0], works=True)
def k_chain(out):
    if 1 < 2 < 3:
        out[0] = 1.0


@case("and / or / not", [1.0, 1.0, 1.0], works=True)
def k_bool(out):
    if 1 < 2 and 3 < 4:
        out[0] = 1.0
    if 1 > 2 or 3 < 4:
        out[1] = 1.0
    if not (1 > 2):
        out[2] = 1.0


@case("unary minus", [-3.0], works=True)
def k_neg(out):
    a = 3.0
    out[0] = -a


@case("bitwise & | ^ << >>", [4.0, 7.0, 3.0, 8.0, 1.0], works=True)
def k_bits(out):
    out[0] = 12 & 5
    out[1] = 5 | 2
    out[2] = 5 ^ 6
    out[3] = 1 << 3
    out[4] = 8 >> 3


@case("conditional expression (x if c else y)", [1.0], works=True)
def k_ifexp(out):
    out[0] = 1.0 if 1 < 2 else 2.0


@case("subscript read and write", [5.0, 5.0], works=True)
def k_subscript(out):
    out[0] = 5.0
    out[1] = out[0]


@case("2D subscript out[i, j]", [1.0, 2.0, 3.0, 4.0], works=True, shape=(2, 2))
def k_subscript2d(out):
    out[0, 0] = 1.0
    out[0, 1] = 2.0
    out[1, 0] = 3.0
    out[1, 1] = 4.0


@case("2D subscript read back", [5.0], works=True, shape=(2, 3))
def k_subscript2d_read(out):
    out[1, 2] = 5.0
    out[0, 0] = out[1, 2]


@case("2D nested loop over both axes", [0.0, 1.0, 2.0, 10.0, 11.0, 12.0],
      works=True, shape=(2, 3))
def k_subscript2d_loop(out):
    for i in range(2):
        for j in range(3):
            out[i, j] = i * 10.0 + j


@case("3D subscript out[i, j, k]",
      [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], works=True, shape=(2, 2, 2))
def k_subscript3d(out):
    v = 1.0
    for i in range(2):
        for j in range(2):
            for k in range(2):
                out[i, j, k] = v
                v = v + 1.0


@case("4D subscript", [5.0], works=True, shape=(2, 2, 2, 2))
def k_subscript4d(out):
    out[1, 0, 1, 1] = 5.0
    out[0, 0, 0, 0] = out[1, 0, 1, 1]


@case("one-element tuple subscript out[i,]", [1.0])
def k_subscript_tuple1(out):
    # Refused rather than read as out[i]: Python does read them the same way,
    # but writing the one-element tuple is far more likely to be a typo.
    out[0,] = 1.0


@case("slice out[0:2] is a view", [7.0, 8.0], works=True)
def k_slice(out):
    # numpy slices are views, so writing through s writes out.
    s = out[0:2]
    s[0] = 7.0
    s[1] = 8.0


@case("slice with a step", [3.0, 2.0, 3.0], works=True)
def k_slice_step(out):
    s = out[1:7:2]          # indices 1, 3 and 5 of an array of 8
    s[0] = 1.0
    s[1] = 2.0
    s[2] = 3.0
    a = out[3]
    b = out[5]
    out[0] = len(s)
    out[1] = a
    out[2] = b


@case("slice with a negative bound", [2.0, 6.0, 7.0], works=True)
def k_slice_negative(out):
    s = out[-2:]            # the last two
    s[0] = 6.0
    s[1] = 7.0
    a = out[6]
    b = out[7]
    out[0] = len(s)
    out[1] = a
    out[2] = b


@case("negative index on an array", [5.0, 7.0], works=True)
def k_index_negative(out):
    out[-1] = 7.0
    out[-8] = out[-1] - 2.0
    out[1] = out[7]


@case("negative index on a list and a tuple", [3.0, 4.0], works=True)
def k_index_negative_list(out):
    l = [1.0, 2.0, 3.0]
    t = (4.0, 5.0)
    out[0] = l[-1]
    out[1] = t[-2]


@case("slice with no bounds at all", [8.0], works=True)
def k_slice_full(out):
    s = out[:]
    out[0] = len(s)


@case("slice in an expression", [1.0])
def k_slice_inexpr(out):
    # Refused: the view has to be declared as a statement, same as a list
    # literal's backing store.
    out[0] = out[0:2][0]


@case("assignment to a slice", [1.0])
def k_slice_store(out):
    # Refused: Python broadcasts over the slice, which is a loop the transcoder
    # would have to invent.
    out[0:2] = 1.0


@case("float()", [2.0], works=True)
def k_float(out):
    out[0] = float(2)


@case("complex() of an array element", [3.0, 4.0, 3.0], works=True)
def k_complex_of_element(out):
    # Recorded as probably not compiling when cast<U, pythonview<V>> was made
    # general -- cast<complex, thing> is not written, so this looked like it
    # would fall to the generic cast. It works: complex() takes two doubles,
    # and each argument is cast on its own.
    out[2] = 3.0
    z = complex(out[2], 4.0)
    out[0] = z.real
    out[1] = z.imag


@case("complex() and .real/.imag", [3.0, 4.0], works=True)
def k_complex(out):
    z = complex(3.0, 4.0)
    out[0] = z.real
    out[1] = z.imag


@case("print()", [1.0], works=True, may_fail={"hip": "device printf goes through hostcall, which needs PCIe atomics between host and GPU; a GPU without them refuses the launch (hipErrorIllegalState)"})
def k_print(out):
    print("hello")
    out[0] = 1.0


@case("int()", [2.0], works=True)
def k_int(out):
    out[0] = int(2.7)


@case("abs()", [3.0], works=True)
def k_abs(out):
    out[0] = abs(-3.0)


@case("min() / max()", [1.0, 2.0], works=True)
def k_minmax(out):
    out[0] = min(1.0, 2.0)
    out[1] = max(1.0, 2.0)


@case("min() / max() of an int and a literal, as an index", [3.0, 0.0, 3.0],
      works=True)
def k_minmax_int_index(out):
    # threadIdx.x is a C++ int and 0 an integer literal (pylong): two
    # integer types. min/max of them used to come out as a double, and a
    # double used as an index crashed the kernel (CUDA error 719) instead of
    # reading a cell. Python's max(int, int) is an int.
    out[0] = 3.0
    i = threadIdx.x  # 0: the harness launches one thread
    out[1] = out[min(max(i - 1, 0), 2)] - 3.0
    out[2] = out[max(i, 0)]


@case("len()", [1.0], works=True)
def k_len(out):
    out[0] = len(out) > 0


@case("list literal", [1.0], works=True)
def k_list(out):
    a = [1.0, 2.0]
    out[0] = a[0]


@case("list element assignment", [5.0], works=True)
def k_list_store(out):
    a = [1.0, 2.0]
    a[1] = 5.0
    out[0] = a[1]


@case("len() of a list", [3.0], works=True)
def k_list_len(out):
    a = [1.0, 2.0, 3.0]
    out[0] = len(a)


@case("list indexed by a loop variable", [6.0], works=True)
def k_list_loop(out):
    # `s` is declared double because 0.0 is, and `s + a[i]` comes out as a
    # thing because a[i] does. Python rebinds the name; C++ has to convert.
    a = [1.0, 2.0, 3.0]
    s = 0.0
    for i in range(3):
        s = s + a[i]
    out[0] = s


@case("list accumulated into a thing", [6.0], works=True)
def k_list_loop_thing(out):
    a = [1.0, 2.0, 3.0]
    s = a[0] - a[0]
    for i in range(3):
        s = s + a[i]
    out[0] = s


@case("two list literals on one line", [1.0, 3.0], works=True)
def k_two_lists(out):
    # The backing stores are named from the line number, so a counter has to
    # separate two literals that share one.
    a = [1.0, 2.0]; b = [3.0, 4.0]
    out[0] = a[0]
    out[1] = b[0]


@case("list literal in an expression", [1.0])
def k_list_inexpr(out):
    # Refused on purpose: the backing store has to be declared as a statement,
    # and only the assignment path knows where the current statement begins.
    out[0] = [1.0, 2.0][0]


@case("tuple literal", [1.0], works=True)
def k_tuple(out):
    a = (1.0, 2.0)
    out[0] = a[0]


@case("tuple read and len()", [2.0, 3.0], works=True)
def k_tuple_read(out):
    a = (1.0, 2.0, 3.0)
    out[0] = a[1]
    out[1] = len(a)


@case("dict literal", [1.0])
def k_dict(out):
    a = {"x": 1.0}
    out[0] = a["x"]


@case("f-string", [1.0])
def k_fstring(out):
    s = f"{1}"
    out[0] = 1.0


@case("string literal assigned", [1.0], works=True)
def k_str(out):
    s = "abc"
    out[0] = 1.0


# --- the math module -------------------------------------------------------


@case("math: roots, powers and exponentials",
      [math.sqrt(2.0), math.exp(1.0), math.expm1(0.5), math.log(math.e),
       math.log2(8.0), math.log10(1000.0), math.log1p(0.5), math.pow(2.0, 10.0)],
      works=True)
def k_math_exp(out):
    out[0] = math.sqrt(2.0)
    out[1] = math.exp(1.0)
    out[2] = math.expm1(0.5)
    out[3] = math.log(math.e)
    out[4] = math.log2(8.0)
    out[5] = math.log10(1000.0)
    out[6] = math.log1p(0.5)
    out[7] = math.pow(2.0, 10.0)


@case("math: log to a base", [math.log(8.0, 2.0)], works=True)
def k_math_log_base(out):
    # The only mapped name that takes either one argument or two.
    out[0] = math.log(8.0, 2.0)


@case("math: trigonometry",
      [math.sin(0.5), math.cos(0.5), math.tan(0.5),
       math.asin(0.5), math.acos(0.5), math.atan(0.5),
       math.atan2(1.0, 2.0), math.hypot(3.0, 4.0)],
      works=True)
def k_math_trig(out):
    out[0] = math.sin(0.5)
    out[1] = math.cos(0.5)
    out[2] = math.tan(0.5)
    out[3] = math.asin(0.5)
    out[4] = math.acos(0.5)
    out[5] = math.atan(0.5)
    out[6] = math.atan2(1.0, 2.0)
    out[7] = math.hypot(3.0, 4.0)


@case("math: hyperbolic",
      [math.sinh(0.5), math.cosh(0.5), math.tanh(0.5),
       math.asinh(0.5), math.acosh(1.5), math.atanh(0.5)],
      works=True)
def k_math_hyperbolic(out):
    out[0] = math.sinh(0.5)
    out[1] = math.cosh(0.5)
    out[2] = math.tanh(0.5)
    out[3] = math.asinh(0.5)
    out[4] = math.acosh(1.5)
    out[5] = math.atanh(0.5)


@case("math: error and gamma functions",
      [math.erf(0.5), math.erfc(0.5), math.gamma(5.0), math.lgamma(5.0)],
      works=True)
def k_math_gamma(out):
    # Python calls it gamma, C calls it tgamma. The Python spelling is the one
    # the transcoder emits, so this is also the case that catches the day
    # someone renames the runtime function to match C.
    out[0] = math.erf(0.5)
    out[1] = math.erfc(0.5)
    out[2] = math.gamma(5.0)
    out[3] = math.lgamma(5.0)


@case("math: floor, ceil and trunc return an int",
      [math.floor(2.7), math.ceil(2.1), math.trunc(2.9),
       math.floor(-2.1), math.ceil(-2.9), math.trunc(-2.9)],
      works=True)
def k_math_rounding(out):
    # In Python 3 these three give an int, not a float, and they disagree about
    # negatives: floor goes down, ceil goes up, trunc goes toward zero.
    out[0] = math.floor(2.7)
    out[1] = math.ceil(2.1)
    out[2] = math.trunc(2.9)
    out[3] = math.floor(-2.1)
    out[4] = math.ceil(-2.9)
    out[5] = math.trunc(-2.9)


@case("math: sign, fmod and remainder",
      [math.fabs(-2.5), math.copysign(3.0, -1.0),
       math.fmod(7.0, -3.0), math.remainder(7.0, 3.0), 7 % -3],
      works=True)
def k_math_fmod(out):
    out[0] = math.fabs(-2.5)
    out[1] = math.copysign(3.0, -1.0)
    # math.fmod keeps the dividend's sign and % keeps the divisor's, so these
    # two lines are 1.0 and -2.0. Both are right; they are different functions.
    out[2] = math.fmod(7.0, -3.0)
    out[3] = math.remainder(7.0, 3.0)
    out[4] = 7 % -3


@case("math: angles and ldexp",
      [math.degrees(math.pi), math.radians(180.0), math.ldexp(3.0, 4)],
      works=True)
def k_math_angles(out):
    out[0] = math.degrees(math.pi)
    out[1] = math.radians(180.0)
    # The exponent is an int, not a double.
    out[2] = math.ldexp(3.0, 4)


@case("math: integer functions",
      [math.gcd(12, 18), math.gcd(-4, 6), math.isqrt(17), math.isqrt(1000000000001)],
      works=True)
def k_math_integer(out):
    out[0] = math.gcd(12, 18)
    out[1] = math.gcd(-4, 6)
    out[2] = math.isqrt(17)
    # Above 2**53 a cast of ::sqrt is off by one, so isqrt corrects its seed.
    out[3] = math.isqrt(1000000000001)


@case("math: predicates",
      [math.isnan(math.nan), math.isinf(math.inf), math.isfinite(1.0),
       math.isfinite(math.inf), math.isclose(0.1 + 0.2, 0.3),
       math.isclose(1.0, 2.0), math.isclose(math.inf, math.inf)],
      works=True)
def k_math_predicates(out):
    out[0] = math.isnan(math.nan)
    out[1] = math.isinf(math.inf)
    out[2] = math.isfinite(1.0)
    out[3] = math.isfinite(math.inf)
    out[4] = math.isclose(0.1 + 0.2, 0.3)
    out[5] = math.isclose(1.0, 2.0)
    # Two equal infinities are close, which only the equality test gives.
    out[6] = math.isclose(math.inf, math.inf)


@case("math: constants", [math.pi, math.e, math.tau], works=True)
def k_math_constants(out):
    out[0] = math.pi
    out[1] = math.e
    out[2] = math.tau


@case("math: of a numpy read", [4.0, 2.0], works=True)
def k_math_of_thing(out):
    # out[0] comes out as a thing, and every pymath function takes its argument
    # through cast<double, T> so that no conversion is needed at the call site.
    out[0] = 4.0
    out[1] = math.sqrt(out[0])


@case("math: through `from math import`", [math.sqrt(2.0), math.pi], works=True)
def k_math_from_import(out):
    # A bare global, resolved by identity against the math module's own dict --
    # which is also what makes the `as root` renaming land on sqrt.
    out[0] = root(2.0)
    out[1] = pi


@case("math: a local shadows an imported constant", [3.0], works=True)
def k_math_local_shadows(out):
    # `pi` is a module-level `from math import pi` in this file. A local of the
    # same name wins, exactly as it does in Python.
    pi = 3.0
    out[0] = pi


@case("math: a name that is not mapped", [1.0])
def k_math_unmapped(out):
    # math.factorial would overflow an int64 where Python's integers do not, so
    # it is refused by name rather than approximated.
    out[0] = math.factorial(5)


@case("math: too many arguments", [1.0])
def k_math_arity(out):
    # math.hypot is variadic from 3.8 on; two is what is mapped.
    out[0] = math.hypot(1.0, 2.0, 2.0)


@case("math: a function used as a value", [1.0])
def k_math_as_value(out):
    f = math.sqrt
    out[0] = f(4.0)


# --- numpy dtypes ----------------------------------------------------------
#
# Every array reaching a kernel used to be refused unless it was float64: the
# device side read each cell as a double and divided the byte stride by 8.
# On a consumer card float64 runs at a fraction of float32, so that refusal
# ruled out most of what a GPU is for.


@case("float32 array, write and read back",
      [float(numpy.float32(0.1)), float(numpy.float32(1.0 / 3.0))],
      works=True, dtype=numpy.float32)
def k_float32(out):
    # The kernel computes in double and the cell is a float32, so what comes
    # back is the double rounded to float32 -- which is what numpy does too.
    out[0] = 0.1
    out[1] = 1.0 / 3.0


@case("float32 array, read the value the host wrote", [-999.0, -998.0],
      works=True, dtype=numpy.float32)
def k_float32_read(out):
    out[1] = out[0] + 1.0


@case("float32 array, two axes", [1.5, 2.5, 3.5, 4.5],
      works=True, shape=(2, 2), dtype=numpy.float32)
def k_float32_2d(out):
    # A float32 row stride is 8 bytes where a float64 one is 16, so this is the
    # case that would still pass if only the one-axis path had been fixed.
    out[0, 0] = 1.5
    out[0, 1] = 2.5
    out[1, 0] = 3.5
    out[1, 1] = 4.5


@case("int64 array, write and read back", [7, -7], works=True, dtype=numpy.int64)
def k_int64(out):
    out[0] = 7
    out[1] = -7


@case("int64 array holds a value a double cannot", [9007199254740993],
      works=True, dtype=numpy.int64)
def k_int64_exact(out):
    # 2**53 + 1. Routing an integer cell through a double loses it -- which is
    # what the old path did, and why the currency between a cell and a kernel
    # is a thing rather than a double.
    out[0] = 9007199254740993


@case("int32 array truncates a float toward zero", [2, -2],
      works=True, dtype=numpy.int32)
def k_int32_truncate(out):
    # numpy: a = numpy.zeros(2, numpy.int32); a[0] = 2.7 gives 2.
    out[0] = 2.7
    out[1] = -2.7


@case("int32 array, read the value the host wrote", [-999, -998],
      works=True, dtype=numpy.int32)
def k_int32_read(out):
    out[1] = out[0] + 1


@case("int16 array, write and read back", [300, -300], works=True, dtype=numpy.int16)
def k_int16(out):
    out[0] = 300
    out[1] = -300


@case("int8 array, write and read back", [100, -100], works=True, dtype=numpy.int8)
def k_int8(out):
    out[0] = 100
    out[1] = -100


@case("uint8 array, write and read back", [200, 0], works=True, dtype=numpy.uint8)
def k_uint8(out):
    out[0] = 200
    out[1] = 0


@case("uint32 array, write and read back", [4000000000], works=True, dtype=numpy.uint32)
def k_uint32(out):
    out[0] = 4000000000


@case("bool array, write and read back", [1.0, 0.0, 1.0],
      works=True, dtype=numpy.bool_)
def k_bool(out):
    out[0] = True
    out[1] = False
    # numpy stores any non-zero as True.
    out[2] = 1.0


@case("float32 slice is a view", [7.0, 8.0], works=True, dtype=numpy.float32)
def k_float32_slice(out):
    out[0] = 1.0
    out[1] = 2.0
    s = out[0:2]
    s[0] = 7.0
    s[1] = 8.0


@case("a dtype no kernel can hold", [1.0], dtype=numpy.float16)
def k_float16(out):
    # float16 would need __half on the device, so the marshaller refuses it by
    # name rather than reading two bytes as something else.
    out[0] = 1.0


# --- non-contiguous arrays -------------------------------------------------
#
# The device side has carried a byte stride per axis for some time, which is
# all a strided array needs. The host side was the part that refused: it asked
# numpy for the array's .data attribute, and that builds a memoryview, which
# only exists for a C-contiguous array.


@case("a strided view, every other element", [1.0, 2.0, 3.0, 4.0],
      works=True, view=lambda a: a[::2])
def k_strided(out):
    # Four elements 16 bytes apart. A kernel that ignored the stride would
    # write the first four cells of the base array, and the view would then
    # read 1.0, 3.0, -999.0, -999.0.
    out[0] = 1.0
    out[1] = 2.0
    out[2] = 3.0
    out[3] = 4.0


@case("a strided view of a float32 array", [1.0, 2.0, 3.0],
      works=True, dtype=numpy.float32, view=lambda a: a[::2])
def k_strided_float32(out):
    # Stride 8 over cells of 4, so neither the stride nor the item size can be
    # assumed from the other.
    out[0] = 1.0
    out[1] = 2.0
    out[2] = 3.0


@case("a transposed array", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
      works=True, shape=(2, 3), view=lambda a: a.T)
def k_transposed(out):
    # out is 3x2 with strides (8, 24): the axis that moves fastest in memory is
    # the first one, which is the opposite of what a C-contiguous array does.
    for i in range(3):
        for j in range(2):
            out[i, j] = i * 2.0 + j + 1.0


@case("one column of a two-axis array", [5.0, 6.0],
      works=True, shape=(2, 4), view=lambda a: a[:, 1])
def k_column(out):
    # Two elements 32 bytes apart, which is a one-axis array whose stride is
    # four items rather than one.
    out[0] = 5.0
    out[1] = 6.0


@case("a reversed view", [1.0, 2.0, 3.0], works=True, view=lambda a: a[::-1])
def k_reversed(out):
    # A negative stride, so numpy's buffer pointer is the *highest* address the
    # array reaches. out[0] is the last cell of the base array.
    out[0] = 1.0
    out[1] = 2.0
    out[2] = 3.0


@case("len() of a strided view", [4.0], works=True, view=lambda a: a[::2])
def k_strided_len(out):
    out[0] = len(out)


@case("an empty array", [1.0], view=lambda a: a[0:0])
def k_empty(out):
    # No cells, so no host range to page-lock. Refused by name rather than
    # registering a span computed from a length of minus one.
    out[0] = 1.0


@case("read at an index whose type is dynamic", [1, 5, 5],
      works=True, dtype=numpy.int64)
def k_dynamic_index(out):
    # j comes out of a numpy read, so its type is thing rather than a scalar.
    # Writing at such an index has always worked; reading at one was refused
    # by a bare "not implemented" thrown from inside a type predicate -- which
    # is every index derived from a kernel parameter, since a parameter is a
    # thing.
    #
    # An int64 array on purpose: numpy raises IndexError for a float index, so
    # a float-valued index has no answer to check. py_index_of traps on one.
    out[0] = 1
    out[1] = 5
    j = out[0]
    out[2] = out[j]


# A float index is an IndexError in numpy. Whenever its type is known at
# transcode time it is refused there, by name; before, it failed in NVRTC with
# "expression must have integral or unscoped enum type" from inside
# hybpython.cuh -- or, on two axes, compiled and silently truncated. One index
# typed thing that turns out to hold a float can only be caught at run time,
# where py_index_of traps; that one is not a case here, because a trap takes the
# CUDA context down with every case after it.

FLOAT_INDEX = "an array index of type float"


@case("read at a float index", [5.0], refused=FLOAT_INDEX)
def k_float_index_read(out):
    out[0] = 5.0
    x = 0.0
    out[1] = out[x]


@case("write at a float index", [5.0], refused=FLOAT_INDEX)
def k_float_index_write(out):
    x = 0.0
    out[x] = 5.0


@case("augmented assignment at a float index", [1.0], refused=FLOAT_INDEX)
def k_float_index_aug(out):
    out[0] = 0.0
    x = 0.0
    out[x] += 1.0


@case("an index that / made a float", [5.0], refused=FLOAT_INDEX)
def k_float_index_div(out):
    # The likeliest way to write one: / is true division in Python 3.
    out[0] = 5.0
    i = threadIdx.x
    out[1] = out[i / 2]


@case("a float on one of two axes", [5.0], shape=(2, 2), refused=FLOAT_INDEX)
def k_float_index_2d(out):
    # This one compiled, and wrote out[0, 0].
    x = 0.7
    out[x, 0] = 5.0


@case("int() of a float, as an index", [7.0, 7.0], works=True)
def k_int_index(out):
    # What the refusal above tells the user to write.
    out[1] = 7.0
    x = 1.5
    out[0] = out[int(x)]


@case("int() of an array element, as an index", [7.0, 7.0, 1.5], works=True)
def k_int_of_element_index(out):
    # This is the whole point of the refusal above: it tells the user to write
    # int(), and the thing they most want to convert is a number they read out
    # of an array. Until cast<U, pythonview<V>> was the general pair, the view
    # a subscript read hands back could only be cast to its own type, so this
    # did not compile.
    out[1] = 7.0
    out[2] = 1.5
    out[0] = out[int(out[2])]


@case("float() of an array element", [5.0, 2.5], works=True)
def k_float_of_element(out):
    # Same cast, same read, a different builtin.
    out[1] = 2.5
    out[0] = float(out[1]) * 2.0


@case("bool() of an array element", [1.0, 0.0], works=True)
def k_bool_of_element(out):
    # And again. Tested through if rather than a store, so that this case
    # answers one question and not two.
    out[1] = 0.0
    if bool(out[1]):
        out[0] = 9.0
    else:
        out[0] = 1.0


# --- intrinsics ------------------------------------------------------------


@case("__syncthreads() through the shipped module", [1.0, 2.0], works=True)
def k_syncthreads(out):
    # One thread here, so this proves the barrier transcodes, links and runs,
    # not that it synchronises -- gpu_endtoend exercises that with a block.
    out[0] = 1.0
    syncthreads()
    out[1] = 2.0


@case("an intrinsic a user declared", [1.0], works=True)
def k_user_intrinsic(out):
    out[0] = 1.0
    threadfence()


@case("an intrinsic missing __hybrid_cuda__func__", [1.0])
def k_half_declared(out):
    # Setting __hybrid_cuda__intrinsic_function__ and nothing else used to
    # segfault the interpreter at transcode: three attribute lookups went
    # unchecked, each feeding the next.
    out[0] = 1.0
    half_declared_intrinsic()


@case("a device function from another module", [42.0], works=True)
def k_devfunc_elsewhere(out):
    out[0] = twice(21.0)


@case("a device function that uses its own module's imports", [5.0], works=True)
def k_devfunc_math(out):
    # Weaker than it reads, and said so here rather than left to be believed:
    # hypot2 needs math, and this file imports math as well, so the kernel's
    # module could resolve it either way. Measured against the transcoder from
    # before each queued function pinned its own module: this case passed there
    # too. The two cases below are the ones that distinguish.
    out[0] = hypot2(3.0, 4.0)


@case("a device function reading its own module's constant", [22.0],
      works=True)
def k_devfunc_constant(out):
    # MID_FACTOR is 11.0 and exists only in _device_functions. Nothing above
    # it defines the name, so it cannot be resolved by accident -- which is
    # what the math case could not say.
    out[0] = by_mid_factor(2.0)


@case("a device function calling one in a third module", [2.75], works=True)
def k_devfunc_three_deep(out):
    # from_inner -> offset_by, which reads INNER_OFFSET = 0.25, two modules
    # down. Pinning each queued function's own module was not enough: the
    # function lookup went through a snapshot of the kernel's module, so this
    # was refused with a bare code 3.
    out[0] = from_inner(2.5)


@case("math two modules down", [2.0 * pi + 1.0], works=True)
def k_devfunc_three_deep_math(out):
    out[0] = ring(1.0)


@case("two device functions with one name, in different modules",
      [20.0, 6.0], works=True)
def k_devfunc_same_name(out):
    # scale here is _device_inner's, times ten. both_scales calls
    # _device_functions' own scale, times three. The device-function map was
    # keyed by name, so whichever was transcoded first answered for both --
    # a wrong answer rather than a refusal, which is worse.
    out[0] = scale(2.0)
    out[1] = both_scales(2.0)


@case("a name that is called and is not there",
      [1.0], refused="is called here but is not a name this kernel can see")
def k_unknown_called(out):
    # The commonest way to reach UNKNOWN_SYMBOL_TYPE -- a forgotten import --
    # and the one path that still threw it bare. GetType names the symbol for
    # an expression or an attribute; a call went through the writer instead.
    out[0] = never_imported_anywhere(1.0)


# --- atomics ---------------------------------------------------------------
#
# The harness launches one thread, so nothing here can prove indivisibility --
# these cases prove the value and the per-dtype path. Contention is proved in
# gpu_endtoend.py, where 1024 threads in 4 blocks add into the same cells.


@case("atomic_add, and the old value it answers", [2.0, 5.0], works=True)
def k_atomic_add(out):
    out[1] = 2.0
    # Adds, then answers what was there: 2.0, leaving 5.0.
    out[0] = atomic_add(out, 1, 3.0)


@case("atomic_add of a negative value", [2.0, -3.0], works=True)
def k_atomic_add_negative(out):
    out[1] = 2.0
    out[0] = atomic_add(out, 1, -5.0)


@case("atomic_add into a float32 array", [2.5, 6.0], works=True,
      dtype=numpy.float32)
def k_atomic_add_f32(out):
    out[1] = 2.5
    out[0] = atomic_add(out, 1, 3.5)


@case("atomic_add into an int64 array", [10, 15], works=True,
      dtype=numpy.int64)
def k_atomic_add_i64(out):
    # No atomicAdd(long long*) exists; unsigned long long adds the same bits.
    out[1] = 10
    out[0] = atomic_add(out, 1, 5.0)


@case("atomic_add into an int32 array", [10, 15], works=True,
      dtype=numpy.int32)
def k_atomic_add_i32(out):
    out[1] = 10
    out[0] = atomic_add(out, 1, 5.0)


@case("atomic_add into a uint32 array", [10, 15], works=True,
      dtype=numpy.uint32)
def k_atomic_add_u32(out):
    out[1] = 10
    out[0] = atomic_add(out, 1, 5.0)


@case("atomic_add into an int16 array", [10, 15], works=True,
      dtype=numpy.int16)
def k_atomic_add_i16(out):
    # Narrower than a word, so this is the compare-and-swap path.
    out[1] = 10
    out[0] = atomic_add(out, 1, 5.0)


@case("atomic_add into an int8 array", [10, 15], works=True,
      dtype=numpy.int8)
def k_atomic_add_i8(out):
    out[1] = 10
    out[0] = atomic_add(out, 1, 5.0)


@case("atomic_add into a uint8 array", [10, 15], works=True,
      dtype=numpy.uint8)
def k_atomic_add_u8(out):
    out[1] = 10
    out[0] = atomic_add(out, 1, 5.0)


@case("atomic_add on a negative int8 cell", [-10, -7], works=True,
      dtype=numpy.int8)
def k_atomic_add_i8_negative(out):
    # The one case that proves the sign extension in the narrow path: the
    # cell's bits come out of the word through int8_t, so 0xF6 is -10 and not
    # 246. Read as unsigned this would answer 246 and store 249.
    out[1] = -10
    out[0] = atomic_add(out, 1, 3.0)


@case("atomic_add of a value read from an array", [2.0, 6.0, 4.0], works=True)
def k_atomic_add_read_value(out):
    # The intrinsic call path emits its arguments with no conversion, so this
    # hands atomic_add the pythonview<thing> every subscript read is typed as
    # -- the shape a histogram of weights is written in.
    out[2] = 4.0
    out[1] = 2.0
    out[0] = atomic_add(out, 1, out[2])


@case("atomic_add at an index read from the array", [7.0, 8.0, 4.0],
      works=True)
def k_atomic_add_dynamic_index(out):
    # The index goes through np_at<thing>, the way a subscript's does, rather
    # than being a literal the generated code can fold.
    out[2] = 4.0
    out[1] = 7.0
    out[0] = 1.0
    out[0] = atomic_add(out, int(out[0]), 1.0)


# --- shared memory ---------------------------------------------------------
#
# One thread here, so these say that the declaration is emitted, that the view
# is built and that a[i] reaches it. Whether a block can actually cooperate
# through it is gpu_endtoend's reduction, which needs more than one thread.


@case("shared memory, write and read back", [1.0, 2.0, 3.0], works=True)
def k_shared(out):
    buf = shared(numpy.float64, 4)
    buf[0] = 1.0
    buf[1] = 2.0
    out[0] = buf[0]
    out[1] = buf[1]
    out[2] = buf[0] + buf[1]


@case("shared memory of float32", [float(numpy.float32(0.1))], works=True)
def k_shared_float32(out):
    # The dtype has to reach the __shared__ declaration itself, not just the
    # view: a float32 cell rounds, and out is float64 here so the rounding can
    # only have happened in shared memory.
    buf = shared(numpy.float32, 4)
    buf[0] = 0.1
    out[0] = buf[0]


@case("shared memory of int32 truncates", [2.0], works=True)
def k_shared_int32(out):
    buf = shared(numpy.int32, 4)
    buf[0] = 2.7
    out[0] = buf[0]


@case("len() of shared memory", [8.0], works=True)
def k_shared_len(out):
    buf = shared(numpy.float64, 8)
    out[0] = len(buf)


@case("two shared buffers in one kernel", [1.0, 2.0], works=True)
def k_shared_two(out):
    # Named after the variable, so two declarations cannot collide.
    a = shared(numpy.float64, 2)
    b = shared(numpy.int32, 2)
    a[0] = 1.0
    b[0] = 2
    out[0] = a[0]
    out[1] = b[0]


@case("shared memory with a count that is not a literal", [1.0])
def k_shared_variable(out):
    # __shared__ needs its size when the kernel is generated, not when it is
    # launched.
    n = 4
    buf = shared(numpy.float64, n)
    out[0] = buf[0]


@case("shared memory of a dtype no kernel can hold", [1.0])
def k_shared_float16(out):
    buf = shared(numpy.float16, 4)
    out[0] = buf[0]


@case("shared memory outside an assignment", [1.0])
def k_shared_inline(out):
    out[0] = shared(numpy.float64, 4)[0]


# --- functions -------------------------------------------------------------


def _twice(x):
    return x * 2.0


# Named so that the caller sorts before the callee, which is the order the
# generated structs used to come out in. _aa_outer returns _zz_inner's call
# directly, so its own return type is _zz_inner's holder::return_t and its
# struct's typedef needs that struct complete -- a declaration cannot do. The
# prototypes are emitted callee-first now; before, this failed in NVRTC with
# "name followed by :: must be a class or namespace name", pointing into
# generated code. Two helpers in one file, in the wrong alphabetical order.


def _aa_outer(x):
    return _zz_inner(x)


def _zz_inner(x):
    return x + 1.0


@case("one device function returning another's call", [3.0], works=True)
def k_proto_order(out):
    out[0] = _aa_outer(2.0)


# Module-level names that the two device functions below also use for their
# parameters. A parameter is a local, and a local wins.
cells = numpy.zeros(2)
gain = 3.0


def _store_into(cells, i):
    cells[i] = 1.0
    return 0


def _with_gain(gain):
    return gain * 2.0


@case("a device function's parameter shadows a module-level name",
      [1.0, 10.0, 3.0], works=True)
def k_param_shadows_global(out):
    # The module's `cells` used to be looked at before the parameter and the
    # kernel refused, since an array cannot be folded in. The module's `gain`
    # is a number, which can: it would have been 6.0, with nothing said.
    _store_into(out, 0)
    out[1] = _with_gain(5.0)
    out[2] = gain


@case("call a device function", [6.0], works=True)
def k_call(out):
    out[0] = _twice(3.0)


@case("call one device function twice", [6.0, 10.0], works=True)
def k_call_twice(out):
    # The second call used to read the callee's parameter types off a vector
    # that had not been filled in yet, which is out of bounds rather than wrong.
    out[0] = _twice(3.0)
    out[1] = _twice(5.0)


def _recurse(n):
    if n <= 0:
        return 0.0
    return 1.0 + _recurse(n - 1)


@case("recursion", [3.0], works=True)
def k_recurse(out):
    out[0] = _recurse(3)


def _defaulted(x, y=2.0):
    return x + y


@case("default argument", [3.0], works=True)
def k_default(out):
    out[0] = _defaulted(1.0)


@case("default argument overridden", [5.0], works=True)
def k_default_given(out):
    out[0] = _defaulted(1.0, 4.0)


def _two_defaults(x, y=2.0, z=10.0):
    return x + y + z


@case("two defaults, one given", [14.0, 16.0], works=True)
def k_two_defaults(out):
    out[0] = _two_defaults(1.0, 3.0)
    out[1] = _two_defaults(1.0, 3.0, 12.0)


def _two(x, y):
    return x + y


@case("keyword argument at call site", [3.0], works=True)
def k_kwarg(out):
    out[0] = _two(1.0, y=2.0)


@case("every argument by keyword, out of order", [3.0], works=True)
def k_kwarg_reordered(out):
    out[0] = _two(y=2.0, x=1.0)


@case("keyword argument that fills a default", [5.0], works=True)
def k_kwarg_default(out):
    out[0] = _defaulted(1.0, y=4.0)


@case("keyword argument that skips a parameter", [13.0])
def k_kwarg_gap(out):
    # Refused: filling the hole left at y would need the callee's default value
    # here, and C++ defaults only cover a trailing run of parameters.
    out[0] = _two_defaults(1.0, z=10.0)


@case("multiple returns in a device function", [1.0], works=True)
def k_multiret(out):
    out[0] = _sign(5.0)


def _sign(x):
    if x > 0.0:
        return 1.0
    return -1.0


@case("lambda inside a kernel", [4.0], works=True)
def k_lambda(out):
    f = lambda v: v * 2.0
    out[0] = f(2.0)


@case("lambda of no arguments", [3.0], works=True)
def k_lambda_noargs(out):
    f = lambda: 3.0
    out[0] = f()


@case("lambda of two arguments", [7.0], works=True)
def k_lambda_two(out):
    f = lambda x, y: x + y
    out[0] = f(3.0, 4.0)


@case("lambda capturing an enclosing local", [6.0], works=True)
def k_lambda_capture(out):
    a = 5.0
    f = lambda v: v + a
    out[0] = f(1.0)


@case("lambda reads its capture at call time", [7.0], works=True)
def k_lambda_latebinding(out):
    # Python closes over the variable, not its value, so this is 7.0 and not
    # 5.0. Capturing by reference is what makes the generated C++ agree.
    a = 5.0
    f = lambda: a
    a = 7.0
    out[0] = f()


@case("lambda called without being bound", [1.0])
def k_lambda_immediate(out):
    # Refused: `auto` has to be declared, and there is nothing to declare here.
    # This used to read the lambda's argument list as an expression and follow
    # it, which is a crash rather than a diagnostic.
    out[0] = (lambda v: v)(1.0)


@case("lambda rebinding a live name", [1.0])
def k_lambda_rebind(out):
    # Refused: `auto x = ...` would be a second declaration of x, and a lambda
    # has no type that could be assigned into the existing one.
    x = 1.0
    x = lambda: 2.0
    out[0] = 1.0


@case("non-ASCII in a comment", [1.0], works=True)
def k_nonascii(out):
    # paramètre accentué
    out[0] = 1.0


@case("docstring", [1.0], works=True)
def k_docstring(out):
    """What this kernel does."""
    out[0] = 1.0


@case("non-ASCII in a docstring", [1.0], works=True)
def k_nonascii_doc(out):
    """Écrit 1 dans la première case."""
    out[0] = 1.0


# --- typed arrays -----------------------------------------------------------
#
# A parameter annotated NDArray[numpy.float32] is an array whose cells the
# kernel reads and writes as that type, without building a thing and without
# asking the tag what the dtype is. What has to hold is that nothing else
# changes: every case here has an unannotated twin somewhere above, and the
# two must write the same numbers.


@case("typed array: float64, read and write", [1.5, 3.0, 4.5], works=True)
def k_typed_float64(out: NDArray[numpy.float64]):
    out[0] = 1.5
    out[1] = out[0] * 2
    out[2] = out[0] + out[1]


@case("typed array: the annotation spelled np. and npt.", [2.0, 4.0], works=True)
def k_typed_spellings(out: npt.NDArray[np.float64]):
    # Matched by the last name, so whatever the module calls numpy works.
    out[0] = 2.0
    out[1] = out[0] + out[0]


@case("typed array: float32 cells round as float32 does",
      [float(numpy.float32(0.1)), float(numpy.float32(0.1)) * 2], works=True,
      dtype=numpy.float32)
def k_typed_float32(out: NDArray[numpy.float32]):
    out[0] = 0.1
    # Read back widened to a double, as an untyped read is.
    out[1] = out[0] * 2


@case("typed array: an integer cell truncates a float toward zero",
      [2, -2, 7, 21], works=True, dtype=numpy.int32)
def k_typed_int32(out: NDArray[numpy.int32]):
    out[0] = 2.7
    out[1] = -2.7
    out[2] = 7
    out[3] = out[2] * 3


@case("typed array: int64 cells hold what a double cannot",
      [9007199254740993, 9007199254740994], works=True, dtype=numpy.int64)
def k_typed_int64(out: NDArray[numpy.int64]):
    out[0] = 9007199254740993
    out[1] = out[0] + 1


@case("typed array: uint8 cells wrap", [200, 44], works=True, dtype=numpy.uint8)
def k_typed_uint8(out: NDArray[numpy.uint8]):
    out[0] = 200
    out[1] = out[0] + 100


@case("typed array: bool cells", [1, 0, 1], works=True, dtype=numpy.bool_)
def k_typed_bool(out: NDArray[numpy.bool_]):
    out[0] = True
    out[1] = 3 < 2
    out[2] = out[0] and not out[1]


@case("typed array: two axes", [0.0, 1.0, 2.0, 10.0, 11.0, 12.0], works=True,
      shape=(2, 3))
def k_typed_two_axes(out: NDArray[numpy.float64]):
    for i in range(2):
        for j in range(3):
            out[i, j] = 10 * i + j


@case("typed array: three axes, read back", [5.0, 6.0], works=True, shape=(2, 2, 2))
def k_typed_three_axes(out: NDArray[numpy.float64]):
    out[1, 1, 1] = 5.0
    out[0, 0, 1] = out[1, 1, 1] + 1.0
    out[0, 0, 0] = out[1, 1, 1]


@case("typed array: augmented assignment", [9.0, 2.0, 3.0], works=True)
def k_typed_augassign(out: NDArray[numpy.float64]):
    out[0] = 4.0
    out[0] += 5.0
    out[1] = 8.0
    out[1] /= 4
    out[2] = 7.0
    out[2] //= 2


@case("typed array: augmented assignment into an integer cell", [12, 3], works=True,
      dtype=numpy.int16)
def k_typed_augassign_int(out: NDArray[numpy.int16]):
    out[0] = 4
    out[0] *= 3
    out[1] = 7
    out[1] //= 2


@case("typed array: a negative index counts from the end",
      [-999.0, -999.0, -999.0, -999.0, -999.0, -999.0, 2.0, 1.0], works=True)
def k_typed_negative(out: NDArray[numpy.float64]):
    out[-1] = 1.0
    out[-2] = out[-1] + 1.0


@case("typed array: a view with a stride", [1.0, 2.0, 3.0, 4.0], works=True,
      view=lambda a: a[::2])
def k_typed_strided(out: NDArray[numpy.float64]):
    for i in range(4):
        out[i] = i + 1.0


@case("typed array: a reversed view", [1.0, 2.0, 3.0], works=True,
      view=lambda a: a[::-1])
def k_typed_reversed(out: NDArray[numpy.float64]):
    for i in range(3):
        out[i] = i + 1.0


@case("typed array: an index that is a thing", [5.0], works=True)
def k_typed_thing_index(out: NDArray[numpy.float64]):
    idx = [0, 1]
    out[idx[0]] = 5.0


def _typed_fill(cells: NDArray[numpy.float64], v):
    cells[1] = v
    return cells[1] * 2


def _untyped_fill(cells, v):
    cells[3] = v
    return cells[3] * 2


@case("typed array: a device function annotated the same", [8.0, 4.0], works=True)
def k_typed_device_function(out: NDArray[numpy.float64]):
    out[0] = _typed_fill(out, 4.0)


@case("typed array: passed to a device function that is not annotated",
      [12.0, -999.0, -999.0, 6.0], works=True)
def k_typed_to_untyped(out: NDArray[numpy.float64]):
    # Outside a subscript the array is a thing, as it always was.
    out[0] = _untyped_fill(out, 6.0)


@case("typed array: an untyped array into an annotated device function",
      [8.0, 4.0], works=True)
def k_untyped_to_typed(out):
    out[0] = _typed_fill(out, 4.0)


def _typed_root(x):
    # Returns a float, which a caller only learns once this body is read.
    return math.sqrt(x)


@case("typed array: a cell combined with what a device function returns",
      [12.0, 7.0, -1.0, 0.75], works=True)
def k_typed_times_call(out: NDArray[numpy.float64]):
    # A float cell and a float result, where the transcoder had inferred a
    # thing for the result: the runtime could not turn the product into one.
    out[3] = 3.0
    out[0] = out[3] * _typed_root(16.0)
    out[1] = out[3] + _typed_root(16.0)
    out[2] = out[3] - _typed_root(16.0)
    out[3] = out[3] / _typed_root(16.0)


@case("typed array: a slice of it", [-999.0, -999.0, 7.0, 8.0], works=True)
def k_typed_slice(out: NDArray[numpy.float64]):
    tail = out[2:6]
    tail[0] = 7.0
    out[3] = tail[0] + 1.0


@case("typed array: atomic_add on it", [3.0, 2.0], works=True)
def k_typed_atomic(out: NDArray[numpy.float64]):
    out[0] = 1.0
    out[1] = 2.0
    atomic_add(out, 0, out[1])


@case("typed array: rebound to another array of the same dtype", [1.0, 2.0],
      works=True)
def k_typed_rebind(out: NDArray[numpy.float64]):
    out[0] = 1.0
    out = out[1:3]
    out[0] = 2.0


@case("typed array: shared memory is typed by its dtype", [4.0, 8.0, 3.0], works=True)
def k_typed_shared(out: NDArray[numpy.float64]):
    buf = shared(numpy.float32, 4)
    buf[0] = 4.0
    buf[1] = buf[0] * 2
    out[0] = buf[0]
    out[1] = buf[1]
    ints = shared(numpy.int32, 2)
    ints[0] = 3.9
    out[2] = ints[0]


@case("typed array: an element type no kernel can hold", [1.0],
      refused="NDArray[complex128] is not an array a kernel can hold")
def k_typed_unknown_element(out: NDArray[numpy.complex128]):
    out[0] = 1.0


@case("typed array: Python's int as the element type", [1.0],
      refused="NDArray[int] is not an array a kernel can hold")
def k_typed_python_int(out: NDArray[int]):
    # Which numpy integer `int` means depends on the platform and on numpy's
    # version, so it is refused rather than guessed.
    out[0] = 1.0


@case("typed array: given an array of another dtype", [1.0], dtype=numpy.float32)
def k_typed_wrong_dtype(out: NDArray[numpy.float64]):
    # Refused at launch, by name: read as float64 these cells would be noise.
    out[0] = 1.0


# ---------------------------------------------------------------------------
# intrinsics spelled per target: hybridizer.intrinsic(name, **{target: name}).
# Down here so that adding them moved no line the golden files record.
# ---------------------------------------------------------------------------


# The default spelling is not a CUDA function, so the case only compiles if
# the CUDA one is the one emitted.
@intrinsic("__not_a_cuda_function", returns=None, cuda="__threadfence", hip="__threadfence", metal="__threadfence")
def fence_spelled_for_cuda():
    return None


# No default, and no CUDA spelling: a call is refused at transcode, by name.
@intrinsic(None, returns=None, metal="threadgroup_barrier_stub")
def metal_only_barrier():
    return None


@intrinsic_type("__not_a_cuda_type", cuda="threadIdx", hip="threadIdx", metal="threadIdx")
class thread_index_spelled_for_cuda(object):
    x: int = 0


# The same with one spelling for every target, and a Python name that is not
# the C++ one. threadIdx and its siblings have never shown whether the declared
# name is the one emitted: theirs is the Python name too.
@intrinsic_type("threadIdx")
class thread_index_by_another_name(object):
    x: int = 0


@case("an intrinsic spelled for cuda among other targets", [1.0], works=True)
def k_intrinsic_per_target(out):
    out[0] = 1.0
    fence_spelled_for_cuda()


@case("an intrinsic type spelled for cuda among other targets", [0.0], works=True)
def k_intrinsic_type_per_target(out):
    out[thread_index_spelled_for_cuda.x] = 0.0


@case("an intrinsic type whose Python name is not its C++ name", [0.0], works=True)
def k_intrinsic_type_renamed(out):
    out[thread_index_by_another_name.x] = 0.0


@case("an intrinsic with no spelling for cuda", [1.0],
      refused="the intrinsic 'metal_only_barrier' has no spelling for target")
def k_intrinsic_no_cuda(out):
    out[0] = 1.0
    metal_only_barrier()


# ---------------------------------------------------------------------------
# % and // on untyped values -- a device function's parameters are things --
# with Python's rules: % takes the divisor's sign, // floors. The typed cases
# above go through another path. Down here so that adding them moved no line
# the golden files record.
# ---------------------------------------------------------------------------


def _mod_untyped(a, b):
    return a % b


def _floordiv_untyped(a, b):
    return a // b


@case("% of two untyped values, signs included",
      [7 % 3, -7 % 3, 7 % -3, -7.5 % 2.0, 7.5 % -2.0], works=True)
def k_mod_untyped(out):
    out[0] = _mod_untyped(7, 3)
    out[1] = _mod_untyped(-7, 3)
    out[2] = _mod_untyped(7, -3)
    out[3] = _mod_untyped(-7.5, 2.0)
    out[4] = _mod_untyped(7.5, -2.0)


@case("// of two untyped values, signs included",
      [7 // 3, -7 // 3, 7 // -3, -7.5 // 2.0, 7.5 // -2.0], works=True)
def k_floordiv_untyped(out):
    out[0] = _floordiv_untyped(7, 3)
    out[1] = _floordiv_untyped(-7, 3)
    out[2] = _floordiv_untyped(7, -3)
    out[3] = _floordiv_untyped(-7.5, 2.0)
    out[4] = _floordiv_untyped(7.5, -2.0)


@case("math: erf and erfc, every branch of fdlibm's",
      [math.erf(1e-300), math.erf(0.5), math.erf(-1.0), math.erf(2.0),
       math.erf(-4.0), math.erf(7.0), math.erfc(0.1), math.erfc(0.5),
       math.erfc(-1.0), math.erfc(2.0), math.erfc(5.0) * 1e12,
       math.erfc(-7.0), math.erfc(27.0) * 1e300 * 1e18, math.erfc(30.0)],
      works=True, shape=14)
def k_math_erf(out):
    # One argument in each interval s_erf.c treats apart; the tails of erfc
    # are scaled, so that the absolute tolerance of the check still sees them.
    out[0] = math.erf(1e-300)
    out[1] = math.erf(0.5)
    out[2] = math.erf(-1.0)
    out[3] = math.erf(2.0)
    out[4] = math.erf(-4.0)
    out[5] = math.erf(7.0)
    out[6] = math.erfc(0.1)
    out[7] = math.erfc(0.5)
    out[8] = math.erfc(-1.0)
    out[9] = math.erfc(2.0)
    out[10] = math.erfc(5.0) * 1e12
    out[11] = math.erfc(-7.0)
    out[12] = math.erfc(27.0) * 1e300 * 1e18   # a subnormal result
    out[13] = math.erfc(30.0)


@case("math: log1p, asinh, acosh and atanh, every branch",
      [math.log1p(1e-20), math.log1p(1e-9), math.log1p(-0.25), math.log1p(0.4),
       math.log1p(3.0), math.log1p(1e300), math.asinh(1e-10), math.asinh(-0.5),
       math.asinh(1.5), math.asinh(-1e300), math.acosh(1.0), math.acosh(1.5),
       math.acosh(5.0), math.acosh(1e300), math.atanh(-0.25), math.atanh(0.99999)],
      works=True, shape=16)
def k_math_inverse_hyperbolic(out):
    # One argument in each interval msun treats apart: the tiny ones, the
    # middle ones, and those where the function is a log of 2|x|.
    out[0] = math.log1p(1e-20)
    out[1] = math.log1p(1e-9)
    out[2] = math.log1p(-0.25)
    out[3] = math.log1p(0.4)
    out[4] = math.log1p(3.0)
    out[5] = math.log1p(1e300)
    out[6] = math.asinh(1e-10)
    out[7] = math.asinh(-0.5)
    out[8] = math.asinh(1.5)
    out[9] = math.asinh(-1e300)
    out[10] = math.acosh(1.0)
    out[11] = math.acosh(1.5)
    out[12] = math.acosh(5.0)
    out[13] = math.acosh(1e300)
    out[14] = math.atanh(-0.25)
    out[15] = math.atanh(0.99999)


@case("math: gamma and lgamma, both signs, small and large",
      [math.gamma(0.5), math.gamma(5.0), math.gamma(-1.5), math.gamma(-0.5),
       math.gamma(10.3), math.gamma(30.7) * 1e-31, math.gamma(150.5) * 1e-261,
       math.gamma(-150.5) * 1e264, math.gamma(1e-25) * 1e-25,
       math.lgamma(0.5), math.lgamma(1.0), math.lgamma(-2.5), math.lgamma(3.5),
       math.lgamma(100.0), math.lgamma(1e-25)],
      works=True, shape=15)
def k_math_gamma_branches(out):
    # Python computes both itself, with Lanczos' approximation, rather than
    # calling the C library: integers from a table, a reflection for x < 0,
    # and pow split in two above 140. Large results are scaled for the check.
    out[0] = math.gamma(0.5)
    out[1] = math.gamma(5.0)
    out[2] = math.gamma(-1.5)
    out[3] = math.gamma(-0.5)
    out[4] = math.gamma(10.3)
    out[5] = math.gamma(30.7) * 1e-31
    out[6] = math.gamma(150.5) * 1e-261
    out[7] = math.gamma(-150.5) * 1e264
    out[8] = math.gamma(1e-25) * 1e-25
    out[9] = math.lgamma(0.5)
    out[10] = math.lgamma(1.0)
    out[11] = math.lgamma(-2.5)
    out[12] = math.lgamma(3.5)
    out[13] = math.lgamma(100.0)
    out[14] = math.lgamma(1e-25)


@case("math: remainder and hypot, halfway and extreme cases",
      [math.remainder(10.0, 3.0), math.remainder(11.0, 3.0),
       math.remainder(7.0, 2.0), math.remainder(5.0, 2.0),
       math.remainder(-7.5, 2.0), math.remainder(1e300, 7.0),
       math.hypot(3.0, 4.0), math.hypot(-5.0, 12.0), math.hypot(0.0, 2.5),
       math.hypot(1e300, 1e300) * 1e-300, math.hypot(1e-300, 2e-300) * 1e300,
       math.hypot(1e-10, 1.0)],
      works=True, shape=12)
def k_math_remainder_hypot(out):
    # remainder rounds the quotient to even on a tie (7 / 2 and 5 / 2), and is
    # exact; hypot neither overflows nor underflows where its result does not.
    out[0] = math.remainder(10.0, 3.0)
    out[1] = math.remainder(11.0, 3.0)
    out[2] = math.remainder(7.0, 2.0)
    out[3] = math.remainder(5.0, 2.0)
    out[4] = math.remainder(-7.5, 2.0)
    out[5] = math.remainder(1e300, 7.0)
    out[6] = math.hypot(3.0, 4.0)
    out[7] = math.hypot(-5.0, 12.0)
    out[8] = math.hypot(0.0, 2.5)
    out[9] = math.hypot(1e300, 1e300) * 1e-300
    out[10] = math.hypot(1e-300, 2e-300) * 1e300
    out[11] = math.hypot(1e-10, 1.0)


def _abs_untyped(v):
    return abs(v)


@case("abs() of an untyped value: an array's cell, a device function's parameter",
      [2.5, -2.5, 4.0, 3.0], works=True)
def k_abs_untyped(out):
    out[1] = -2.5
    out[0] = abs(out[1])
    out[2] = _abs_untyped(-4.0)
    out[3] = _abs_untyped(-3)


@case("and / or over more than two operands: every operand is tested",
      [0.0, 1.0, 1.0, 0.0], works=True)
def k_bool_chain(out):
    # `a and b and c` is one BoolOp with three values. Only the first two
    # were read, so out[0] came out 1.0 and out[2] 0.0: the operands after
    # the second were dropped without a word.
    a = 1
    out[0] = 0.0
    if a > 0 and a < 2 and a > 5 and a < 9:
        out[0] = 1.0
    out[1] = 0.0
    if a > 0 and a < 2 and a < 3 and a != 4:
        out[1] = 1.0
    out[2] = 0.0
    if a > 5 or a > 6 or a == 1:
        out[2] = 1.0
    out[3] = 0.0
    if a > 5 or a > 6 or a > 7 or a > 8:
        out[3] = 1.0


@case("statements whose generated code is longer than 1024 characters",
      [24.0, 24.0, 1.0, 24.0, 24.0], works=True)
def k_long_statements(out):
    # Each + is some seventy characters of generated code. Statements and
    # expressions were formatted into 1024-byte buffers, and a longer one
    # was cut short: the target compiler then saw unbalanced parentheses.
    a = 1.0
    out[0] = (a + a + a + a + a + a + a + a + a + a + a + a
              + a + a + a + a + a + a + a + a + a + a + a + a)
    b = (a + a + a + a + a + a + a + a + a + a + a + a
         + a + a + a + a + a + a + a + a + a + a + a + a)
    out[1] = b
    out[2] = 0.0
    if (a + a + a + a + a + a + a + a + a + a + a + a
            + a + a + a + a + a + a + a + a + a + a + a + a) > 23.5:
        out[2] = 1.0
    out[3] = 0.0
    for _ in range(int(a + a + a + a + a + a + a + a + a + a + a + a
                       + a + a + a + a + a + a + a + a + a + a + a + a)):
        out[3] += 1.0
    out[4] = 0.0
    out[4] += (a + a + a + a + a + a + a + a + a + a + a + a
               + a + a + a + a + a + a + a + a + a + a + a + a)


# What Metal cannot run, and why: a failure there is reported with its reason
# rather than as a regression (see may_fail). Here rather than on each case so
# that no line the golden files record moved.
_NO_ATOMIC64 = ("Metal has no 64-bit atomics: an atomic add on a float64 or int64 cell "
                "is refused with a TypeError")
_METAL = {
    "print()": "a Metal kernel has no console in this version; print is refused by name",
    "atomic_add, and the old value it answers": _NO_ATOMIC64,
    "atomic_add of a negative value": _NO_ATOMIC64,
    "atomic_add into an int64 array": _NO_ATOMIC64,
    "atomic_add of a value read from an array": _NO_ATOMIC64,
    "atomic_add at an index read from the array": _NO_ATOMIC64,
    "typed array: atomic_add on it": _NO_ATOMIC64,
    "recursion": "MSL has no recursive calls (the Metal compiler gave a wrong answer "
                 "rather than an error); refused by name",
    "an intrinsic with no spelling for cuda": "Metal is the target this case gives a "
                                              "spelling, a stub that does not exist",
}
for _k, _c in enumerate(CASES):
    if _c[0] in _METAL:
        CASES[_k] = _c[:8] + (dict(_c[8] or {}, metal=_METAL[_c[0]]),)


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


def dump_wanted(label):
    if "--dump" not in sys.argv:
        return False
    i = sys.argv.index("--dump")
    if i + 1 >= len(sys.argv):
        return True
    return sys.argv[i + 1].lower() in label.lower()


def run_case(label, fn, expected, shape, dtype, view):
    stage = "transcode"
    try:
        hc = hybridizer.processfunction(fn)
        if dump_wanted(label):
            print("\n----- %s -----\n%s" % (label, hc["source"]))
        stage = "compile"
        hc = hybridizer.compile(hc)
        stage = "launch"
        dt = numpy.float64 if dtype is None else dtype
        base = numpy.full(N if shape is None else shape, fill_for(dt), dtype=dt)
        out = base if view is None else view(base)
        hybridizer.launch(hc, 1, 1, 1, 1, 1, 1, 0, 0, out)
        stage = "verify"
        # ravel and not reshape: a non-contiguous view has to be copied to be
        # read flat, and ravel says so where reshape(-1) only implies it.
        got = list(numpy.ravel(out)[: len(expected)])
        ok = all(abs(g - e) < 1e-9 for g, e in zip(got, expected))
        if not ok:
            return "verify", "got %s want %s" % (
                ["%.4g" % g for g in got], ["%.4g" % e for e in expected])
        return None, None
    except Exception as exc:  # noqa: BLE001
        msg = str(exc).replace("\n", " | ")
        return stage, msg[:150]


def main():
    backend = hybridizer.init()
    print("hybridizer", hybridizer.version(), " backend", backend)
    print()

    # A case's `may_fail` names the backends on which it depends on the
    # machine rather than on hybridizer -- device printf on AMD needs PCIe
    # atomics, for one. There a failure is reported with its reason and is
    # not a regression, and a success is not news either.
    rows = []
    refusals = {}
    for label, fn, expected, works, shape, dtype, view, refused, may_fail in CASES:
        stage, msg = run_case(label, fn, expected, shape, dtype, view)
        excuse = (may_fail or {}).get(backend) if stage is not None else None
        rows.append((label, works, stage, msg, excuse))
        if refused is not None:
            refusals[label] = (stage == "transcode") and (refused in msg)

    working = [r for r in rows if r[2] is None]
    # recorded ok and failed; or recorded as refused and was not, by name
    broke = [r for r in rows if r[4] is None and ((r[2] is not None and r[1]) or
             (r[0] in refusals and not refusals[r[0]]))]
    fixed = [r for r in rows if r[2] is None and not r[1] and r[0] not in refusals]

    for label, works, stage, msg, excuse in rows:
        mark = "ok  " if stage is None else "FAIL"
        note = ""
        if excuse is not None:
            mark, note = "MAY ", "   <-- depends on the machine on %s: %s" % (backend, excuse)
        elif label in refusals:
            mark = "REF " if refusals[label] else "FAIL"
            if not refusals[label]:
                note = "   <-- REGRESSION, was recorded as refused by name"
        elif stage is None and not works:
            note = "   <-- newly working, set works=True"
        elif stage is not None and works:
            note = "   <-- REGRESSION, was recorded as working"
        print("  %s  %-42s %s%s" % (
            mark, label,
            "" if stage is None else "[%s] %s" % (stage, msg),
            note))

    print()
    print("%d of %d cases work" % (len(working), len(CASES)))

    print()
    print("=== where the failures land ===")
    for st in ("transcode", "compile", "launch", "verify"):
        group = [r for r in rows if r[2] == st]
        if not group:
            continue
        print()
        print("-- %s (%d)" % (st, len(group)))
        for label, _, _, msg, _ in group:
            print("   %-42s %s" % (label, msg))

    if broke or fixed:
        print()
        if broke:
            print("RECORD MISMATCH: %d case(s) that were working, or refused "
                  "by name, no longer are:" % len(broke))
            for label, _, stage, msg, _ in broke:
                print("   %-42s %s" % (label, "ran without being refused"
                                       if stage is None else "[%s] %s" % (stage, msg)))
        if fixed:
            print("RECORD MISMATCH: %d case(s) now work and are still recorded "
                  "as broken:" % len(fixed))
            for label, _, _, _, _ in fixed:
                print("   %s" % label)
        return 1

    print()
    print("record matches reality")
    return 0


# ---------------------------------------------------------------------------
# In and Out on a parameter, down here so that no line the golden files record
# moved. The harness launches with arrays="map", where a direction changes no
# transfer, so these record what the transcoder takes and what it refuses;
# what a direction does to the copies is run in gpu_endtoend.py.
# ---------------------------------------------------------------------------

from hybridizer import In, Out  # noqa: E402


@case("In and Out: a typed array marked Out", [3.0, 4.0], works=True)
def k_out_typed(out: Out[NDArray[numpy.float64]]):
    out[0] = 3.0
    out[1] = out[0] + 1.0


@case("In and Out: a bare Out, an untyped array", [5.0], works=True)
def k_out_bare(out: Out):
    out[0] = 5.0


@case("In and Out: spelled hybridizer.Out, around npt.NDArray", [6.0], works=True)
def k_out_dotted(out: hybridizer.Out[npt.NDArray[np.float64]]):
    out[0] = 6.0


def _first_doubled(a: In[NDArray[numpy.float64]]):
    return a[0] * 2.0


@case("In and Out: In on a device function's parameter it only reads", [4.0, 8.0],
      works=True)
def k_in_device_parameter(out):
    out[0] = 4.0
    out[1] = _first_doubled(out)


def _write_first(a, v):
    a[0] = v
    return 0


@case("In and Out: an In array written by a device function", [7.0], works=True)
def k_in_written_elsewhere(out: In):
    # Only a store in the function that declares In is refused; what the
    # array is handed to is not followed. Mapped, the write lands.
    _write_first(out, 7.0)


@case("In and Out: a store into an In parameter", [1.0],
      refused="a store into 'out', a parameter annotated In")
def k_in_store(out: In[NDArray[numpy.float64]]):
    out[0] = 1.0


@case("In and Out: an augmented store into an In parameter, two axes", [1.0],
      shape=(2, 2), refused="a store into 'out', a parameter annotated In")
def k_in_augmented_store(out: In):
    i = 0
    while i < 2:
        out[i, 1] += 1.0
        i += 1


@case("In and Out: a store into a subscript of an In parameter", [1.0],
      refused="a store into 'out', a parameter annotated In")
def k_in_nested_store(out: In):
    out[0][0] = 1.0


def _store_first(a: In, v):
    a[0] = v
    return 0


@case("In and Out: a store into a device function's In parameter", [1.0],
      refused="a store into 'a', a parameter annotated In")
def k_in_device_store(out):
    _store_first(out, 1.0)


@case("In and Out: Out on a number", [1.0],
      refused="the annotation of 'n': Out[int]; a number is passed by value")
def k_out_number(out, n: Out[int]):
    out[0] = n


@case("In and Out: In around something not an array", [1.0],
      refused="the annotation of 'out': In[list]; In and Out wrap an NDArray[...] annotation")
def k_in_list_type(out: In[list]):
    out[0] = 1.0


@case("In and Out: an element type no kernel can hold, inside In", [1.0],
      refused="NDArray[int] is not an array a kernel can hold")
def k_in_typed_python_int(out: In[NDArray[int]]):
    out[0] = 1.0


if __name__ == "__main__":
    sys.exit(main())
