# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The python backend: a kernel run on the host, one call per GPU thread.

What the extension does on a device, done here in Python and in the same
order -- the launch's arguments checked and refused as launch refuses them
(native/module/Launch.cpp, native/runtime/Marshaller.cpp), the kernel run,
the first exception a thread raised raised again once every thread is done
-- with the function processfunction kept in the kernel dict standing in for
the compiled image, and the host's memory for the device's: a device array
(device_array) holds a numpy array of its own. The settings are in
hybridizer/python.py, and what each one means is said there.

The intrinsics (hybridizer/intrinsics.py) find the GPU thread they are
called from in intrinsics._device.thread, which this module sets on whichever
OS thread is running one: a _GpuThread, holding the thread's indices and
answering shared(), atomic_add() and syncthreads() for it.

Three ways to run a block, chosen per launch:

  _run_in_a_loop       the calling thread calls the function for each GPU
                       thread in turn. For a kernel that cannot reach a
                       barrier, or a block of one thread.
  _TakingTurns         one OS thread per GPU thread of the block, only one of
                       them running at a time: the next starts when the one
                       running reaches syncthreads() or ends. For a kernel
                       that may reach a barrier. Deterministic.
  _FreeRunning         one OS thread per GPU thread of the block, all running
                       at once, with a real barrier. hybridizer.python's
                       free_running.

Blocks run one after the other in all three, so that no more than a block's
worth of threads is ever alive.
"""

import builtins
import contextlib
import os
import random
import re
import sys
import threading
import time
import types
import warnings

from . import _hybridizer as _native
from . import intrinsics as _intrinsics
from . import python as _settings

# What launch takes before the kernel's own arguments, and the most of those.
_FIXED = 9
_MAX_PARAMS = 256
_LAUNCH_INTEGERS = ("gridx", "gridy", "gridz", "blockx", "blocky", "blockz", "shared", "stream")
_INT_MAX = 2 ** 31 - 1
# The most threads a block can have on any of the GPU backends; more is
# refused, as a GPU refuses it, rather than started as that many OS threads.
_MAX_BLOCK = 1024
# CPython's Windows GIL wait truncates microseconds to whole milliseconds.
# Request a nonzero wait there when free-running threads compete for the GIL.
_FREE_SWITCH = 0.001 if sys.platform == "win32" else 1e-5
# How long a launch given up waits for its OS threads, all told, in seconds,
# and how often within that time one still in the kernel's code is
# interrupted again (it may have swallowed the last one).
_STOP_WAIT = 1.0
_STOP_AGAIN = 0.05


# ---------------------------------------------------------------------------
# strictness, and the kernel dict
# ---------------------------------------------------------------------------


def is_strict():
    """hybridizer.python.strict, or HYBRIDIZER_PYTHON_STRICT when it is None."""
    if _settings.strict is not None:
        return bool(_settings.strict)
    value = os.environ.get("HYBRIDIZER_PYTHON_STRICT", "")
    return value.strip().lower() not in ("0", "false", "no", "off")


def processfunction(function, target=None, precision=None):
    """processfunction under the python backend: transcoded all the same, for
    `target` or else CUDA, so that what runs here is what a GPU would take.

    Strict, a refusal is raised as it is. Otherwise it is a TranscodeWarning,
    and the kernel dict holds what the python backend needs to run the
    function, under target "python", which the GPU backends refuse by name.

    precision="single" with no target is this backend's, which runs Python's
    floats: a PrecisionWarning, and the kernel is transcoded in double. With
    a target, the extension decides, as it does for that target anywhere; a
    Metal single-precision kernel it refuses is refused here too.
    """
    single = isinstance(precision, str) and precision == "single"
    if single and target is None:
        _native._warn_precision("processfunction", "python")
        precision = None
    try:
        return _native.processfunction(function, target="cuda" if target is None else target,
                                       precision=precision)
    except RuntimeError as exc:
        if (single and target == "metal") or is_strict() or not callable(function):
            raise
        refusal = str(exc)
    name = getattr(function, "__name__", "kernel")
    warnings.warn("the transcoder refused %s, which will run on the python backend only, "
                  "because hybridizer.python.strict is off: %s" % (name, refusal),
                  _settings.TranscodeWarning, stacklevel=3)
    return {"target": "python", "kernelname": name, "function": function, "refused": refusal}


def _kernel_function(kernel, where):
    """The function a kernel dict was transcoded from, which is what runs."""
    if not isinstance(kernel, dict) or not isinstance(kernel.get("kernelname"), str):
        if where == "compile":
            raise TypeError("compile: expected the dict processfunction returns")
        raise TypeError("launch: the first argument must be a kernel, the dict processfunction returns")
    function = kernel.get("function")
    if not callable(function):
        raise ValueError("%s: kernel '%s' was transcoded for %s and holds no function, which is "
                         "what the python backend runs" % (where, kernel["kernelname"],
                                                           kernel.get("target", "a GPU")))
    # Transcoded in single precision for Metal: the function runs here with
    # Python's floats, said each time, and the dict is left for Metal as it is.
    if kernel.get("precision") == "single":
        _native._warn_precision(where, "python")
    return function


def compile(kernel, boundscheck=True):
    """compile under the python backend: nothing to compile.

    It checks that it was given a kernel with a function to run, records
    `boundscheck` as every backend does -- an index here is always checked,
    by Python -- and answers the same dict.
    """
    _kernel_function(kernel, "compile")
    kernel["boundscheck"] = bool(boundscheck)
    return kernel


# ---------------------------------------------------------------------------
# launch's own arguments
# ---------------------------------------------------------------------------


def _arrays_keyword(kwargs):
    """arrays="map" or "copy", the one keyword launch takes: whether it is
    "copy". The kernel is handed the caller's arrays either way, which is
    what both modes come to for a writable array; see _read_only_arrays for
    a read-only one."""
    copy = False
    for key, value in kwargs.items():
        if key != "arrays":
            raise TypeError("launch: unexpected keyword argument '%s'; the kernel's arguments are "
                            "positional, and launch itself takes only arrays=" % key)
        if not isinstance(value, str) or value not in ("map", "copy"):
            raise ValueError('launch: arrays must be "map" or "copy", not %r' % (value,))
        copy = (value == "copy")
    return copy


@contextlib.contextmanager
def _arrays_as_a_device_sees_them(values, copy, directions, held):
    """The kernel's numpy arguments as a device sees them (docs/architecture.md,
    "4. launch"), `values` changed in place for the length of the launch.

    Copied, an array whose memory does not come back is an input: the kernel
    writes into a copy of its own. Its memory comes back when the array, or a
    view passed for another parameter whose memory overlaps it, is writable
    and not In -- the device's rule for views merged into one range. An Out
    array is handed over as itself: there is nothing here that is not the
    caller's memory, so the kernel sees what it held.

    Mapped, a direction changes nothing, and neither does the read-only flag:
    the kernel writes into the caller's memory. So does a read-only array
    whose memory comes back when copied. Such an array is made writable for
    the launch where numpy allows it, and read-only again after.

    `held` is the ids of the device arrays' cells, which are what they are.
    """
    numpy = sys.modules.get("numpy")
    flipped = []
    try:
        if numpy is not None:
            arrays = [k for k, value in enumerate(values)
                      if isinstance(value, numpy.ndarray) and id(value) not in held]
            back = _brought_back(values, arrays, directions, numpy) if copy else None
            copies = {}
            for k in arrays:
                value = values[k]
                if back is not None and k not in back:
                    # One copy for one array passed twice, as one range.
                    if id(value) not in copies:
                        copies[id(value)] = value.copy()
                    values[k] = copies[id(value)]
                    continue
                if value.flags.writeable:
                    continue
                try:
                    value.flags.writeable = True
                except ValueError:      # memory numpy will not write, a bytes object's
                    continue
                flipped.append(value)
        yield
    finally:
        for value in flipped:
            value.flags.writeable = False


def _brought_back(values, arrays, directions, numpy):
    """Of the arguments at `arrays`, those whose memory a copied launch brings
    back: each that overlaps, through any chain of overlapping arguments, one
    that is writable and not In."""
    parent = list(range(len(arrays)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(len(arrays)):
        for b in range(a + 1, len(arrays)):
            if numpy.may_share_memory(values[arrays[a]], values[arrays[b]]):
                parent[root(a)] = root(b)
    writes = set(root(i) for i, k in enumerate(arrays)
                 if values[k].flags.writeable and directions[k] != "in")
    return set(k for i, k in enumerate(arrays) if root(i) in writes)


def _launch_integer(value, name, low, high):
    import operator

    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError("launch: %s must be an integer, not %.100s"
                        % (name, type(value).__name__)) from None
    if number < low or number > high:
        raise ValueError("launch: %s is out of range" % name)
    return number


# ---------------------------------------------------------------------------
# the kernel's arguments, checked as the marshaller checks them
# ---------------------------------------------------------------------------

# The dtypes a kernel can hold, by the buffer format code and the width numpy
# gives them (Marshaller::NumpyFormats): 'l' is 8 bytes where long is, 4 on
# Windows.
_FORMATS = {
    ("d", 8): "float64", ("f", 4): "float32",
    ("q", 8): "int64", ("l", 8): "int64", ("l", 4): "int32", ("i", 4): "int32",
    ("h", 2): "int16", ("b", 1): "int8",
    ("Q", 8): "uint64", ("L", 8): "uint64", ("L", 4): "uint32", ("I", 4): "uint32",
    ("H", 2): "uint16", ("B", 1): "uint8", ("?", 1): "bool_",
}

# A typed array's cell type, as argtypes spells it, to numpy's name for it.
_CELLS = {
    "double": "float64", "float": "float32", "int64_t": "int64", "int32_t": "int32",
    "int16_t": "int16", "int8_t": "int8", "uint64_t": "uint64", "uint32_t": "uint32",
    "uint16_t": "uint16", "uint8_t": "uint8", "bool": "bool_",
}


class _Refused(Exception):
    """An argument the launch refuses. `code` for the refusals the extension
    reports by number only, `message` for those it words."""

    def __init__(self, message=None):
        Exception.__init__(self, message)
        self.message = message


def _unbox(value):
    """A numpy scalar or zero-axis array as the Python number it holds, the
    way the marshaller takes one (UnboxNumpyScalar); anything else as it is."""
    kind = type(value)
    if kind in (int, float, bool, complex, list, tuple):
        return value
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return value
    if isinstance(value, numpy.generic) or (isinstance(value, numpy.ndarray) and value.ndim == 0):
        return value.item()
    return value


def _array_dtype(array, empty="there is no memory to map"):
    """The numpy name of an array's dtype, after the checks the marshaller
    makes of any array (NumpyArrayKind, then MapNumpyArray's empty axis), in
    its order; device_array words the last one its own way."""
    if not 1 <= array.ndim <= 4:
        raise _Refused("A numpy argument has an unsupported number of axes")
    if not array.dtype.isnative:
        raise _Refused("A numpy argument is not in native byte order; "
                       "convert it with a.astype(a.dtype.newbyteorder('='))")
    name = _FORMATS.get((array.dtype.char, array.dtype.itemsize))
    if name is None:
        raise _Refused("A numpy argument has a dtype no kernel can hold: '%s'" % array.dtype.char)
    if 0 in array.shape:
        raise _Refused("A numpy argument has an empty axis; %s" % empty)
    return name


def _type_name(kind):
    """A type's name as the extension prints it (tp_name): a builtin's or a
    class's own name, a C type's with its module -- numpy.float64."""
    module = getattr(kind, "__module__", "builtins")
    if module == "builtins" or getattr(kind, "__flags__", 0) & (1 << 9):   # a heap type
        return kind.__name__
    return "%s.%s" % (module, getattr(kind, "__qualname__", kind.__name__))


# ---------------------------------------------------------------------------
# device arrays: the host's memory is this backend's device memory
# ---------------------------------------------------------------------------


def dtype_name(dtype):
    """A dtype as the extension names one in a message: float64, bool_."""
    return _FORMATS.get((dtype.char, dtype.itemsize), "?")


def shape_text(shape):
    """A shape as the extension writes one: (4,), (2, 3)."""
    if len(shape) == 1:
        return "(%d,)" % shape[0]
    return "(%s)" % ", ".join("%d" % n for n in shape)


def _cells_of(a, where):
    """a's dtype name, after the checks device_array and copy_from make of an
    array (DeviceArray.cpp), raised as they raise them."""
    numpy = sys.modules.get("numpy")
    if numpy is None or not isinstance(a, numpy.ndarray):
        raise TypeError("%s: a must be a numpy array, not %.100s" % (where, _type_name(type(a))))
    try:
        return _array_dtype(a, empty="there is no memory to copy to the device")
    except _Refused as refusal:
        raise RuntimeError("%s: %s" % (where, refusal.message)) from None


def device_array(a, arrays="copy"):
    """device_array under the python backend: a's cells copied once,
    contiguous and in C order, into an array of the host's own, held by a
    hybridizer.python.DeviceArray. The refusals are the extension's."""
    if not (isinstance(arrays, str) and arrays == "copy"):
        if isinstance(arrays, str) and arrays == "map":
            raise ValueError('device_array: arrays="map", a device array that is a view of the host '
                             'array, is not available yet; arrays="copy", the default, copies its '
                             'cells once')
        raise ValueError('device_array: arrays must be "copy", not %r' % (arrays,))
    _cells_of(a, "device_array")
    import numpy

    return _settings.DeviceArray._holding(numpy.array(a, order="C", copy=True))


def device_empty(shape, dtype=None):
    """device_empty under the python backend: an array of the host's own,
    uninitialised as numpy.empty leaves it. The refusals are the extension's,
    which reads shape and dtype off the same view of one cell."""
    import numpy

    like = numpy.broadcast_to(numpy.empty((), dtype), shape)
    if 1 <= like.ndim <= 4 and 0 in like.shape:
        raise ValueError("device_empty: every axis of shape must have at least one cell, not %s"
                         % shape_text(like.shape))
    _cells_of(like, "device_empty")
    return _settings.DeviceArray._holding(numpy.empty(like.shape, like.dtype))


def copy_into(cells, a):
    """DeviceArray.copy_from under the python backend: a's cells into the
    device array's, which keep their memory; a has their shape and dtype,
    and may be laid out any way."""
    given = _cells_of(a, "copy_from")
    if given != dtype_name(cells.dtype) or a.shape != cells.shape:
        raise ValueError("copy_from: the array is %s of shape %s, and this device array holds %s "
                         "of shape %s" % (given, shape_text(a.shape), dtype_name(cells.dtype),
                                          shape_text(cells.shape)))
    cells[...] = a


def _device_cells(value):
    """The cells a device array argument is handed to the kernel as -- its
    own, which is what a device does -- or a refusal in the marshaller's
    words: one that was freed, or one of a GPU backend's, which holds device
    memory this backend cannot read without a GPU's copy."""
    if isinstance(value, _settings.DeviceArray):
        if value._cells is None:
            raise _Refused("A device array argument has been freed")
        return value._cells
    raise _Refused("A device array argument was allocated under %s, and the backend in use is "
                   "python: a device array is only usable under the backend it was allocated in"
                   % value.backend)


def _is_device_array(value):
    return isinstance(value, (_settings.DeviceArray, _native.DeviceArray))


# ---------------------------------------------------------------------------
# a cell, as the device reads and writes it
# ---------------------------------------------------------------------------

# A 64-bit integer's range, where a float is past it, and the largest
# finite float32.
_INT64_LOW, _INT64_HIGH = -2 ** 63, 2 ** 63 - 1
_TWO_63 = 9223372036854775808.0
_FLOAT32_MAX = 3.4028234663852886e+38

# The class of the arrays a kernel is handed, made the first time a launch
# needs it: numpy is imported only by those who use it.
_KERNEL_ARRAY = None
# How a number is stored into a cell, by dtype.
_WRITERS = {}


def _as_integer(value, numpy):
    """A number on its way into an integer cell, as np_as_integer
    (hybpython.core.h) takes it, or None for what is not a real number: a
    bool is 0 or 1, a float is truncated toward zero into a 64-bit integer.
    C leaves NaN and a float past that range undefined, and the devices
    disagree: Metal's emulated double gives 0 for NaN and the range's
    nearest end, CUDA gives -2**63 for NaN, HIP 0x7FFFFFFF00000000 past the
    range. This does as Metal does, rather than raising."""
    if isinstance(value, numpy.generic):
        value = value.item()
    if isinstance(value, int):          # bool included
        return int(value)
    if not isinstance(value, float):
        return None
    if value != value:
        return 0
    if value >= _TWO_63:
        return _INT64_HIGH
    if value < -_TWO_63:
        return _INT64_LOW
    return int(value)


def _writer(dtype, numpy):
    """How one value is stored into a cell of `dtype`, as np_poke stores it,
    whichever numpy this is: write(array, key, value).

    Into an integer cell, a number is reduced modulo 2**bits (_as_integer
    first for a float); into a float cell, an integer is the 64-bit integer
    the device holds, converted to a double, and a double past float32's range
    is an infinity, without numpy's warning; into a bool cell, a number is its
    truth. Anything else -- an array, a sequence, a complex number into a real
    cell -- is numpy's to store or refuse, and so is a cell of a dtype no
    kernel argument can have (a shared() array of a kernel kept with strict
    off)."""
    setitem = numpy.ndarray.__setitem__
    generic = numpy.generic
    kind, size = dtype.kind, dtype.itemsize
    if kind in "iu" and size in (1, 2, 4, 8):
        span = 1 << (8 * size)
        low = -(span >> 1) if kind == "i" else 0
        high = low + span - 1

        def write(array, key, value):
            if type(value) is not int:
                number = _as_integer(value, numpy)
                if number is None:
                    setitem(array, key, value)
                    return
                value = number
            if not low <= value <= high:
                value = (value - low) % span + low
            setitem(array, key, value)
        return write
    if kind == "f" and size in (4, 8):
        single = (size == 4)

        def write(array, key, value):
            if isinstance(value, generic):
                value = value.item()
            if isinstance(value, int):
                if not _INT64_LOW <= value <= _INT64_HIGH:
                    value = (value - _INT64_LOW) % 2 ** 64 + _INT64_LOW
                value = float(value)
            if single and type(value) is float and not -_FLOAT32_MAX <= value <= _FLOAT32_MAX \
                    and value == value:
                with numpy.errstate(over="ignore"):
                    setitem(array, key, value)
                return
            setitem(array, key, value)
        return write
    if kind == "b":
        def write(array, key, value):
            if isinstance(value, generic):
                value = value.item()
            if isinstance(value, (int, float, complex)):
                value = bool(value)
            setitem(array, key, value)
        return write
    return setitem


def _store(array, key, value, numpy):
    """array[key] = value, stored as the device stores it (_writer)."""
    write = _WRITERS.get(array.dtype)
    if write is None:
        write = _WRITERS[array.dtype] = _writer(array.dtype, numpy)
    write(array, key, value)


def _kernel_array(numpy):
    """The class of the arrays a kernel is handed: a view of the same memory,
    still an ndarray, whose cells read as the Python number the device
    computes with -- a float, an int, a bool -- rather than numpy's scalar,
    and are written as the device writes them (_writer). numpy 2 adds a
    float32 scalar to a Python float in float32 (NEP 50), and refuses a
    Python int that does not fit an integer cell; the device reads a cell
    into a double or a 64-bit integer, and converts as C does when it
    stores. Made once, the first time it is needed."""
    global _KERNEL_ARRAY
    if _KERNEL_ARRAY is not None:
        return _KERNEL_ARRAY
    generic = numpy.generic
    getitem = numpy.ndarray.__getitem__

    class _Cells(numpy.ndarray):
        __slots__ = ()

        # Iterating over one goes through here too.
        def __getitem__(self, key):
            value = getitem(self, key)
            return value.item() if isinstance(value, generic) else value

        def __setitem__(self, key, value):
            _store(self, key, value, numpy)

    _Cells.__module__ = __name__
    _Cells.__qualname__ = "_Cells"
    _KERNEL_ARRAY = _Cells
    return _Cells


# The functions a cell read or store goes through.
_VIEW_FRAMES = ("__getitem__", "__setitem__", "_store", "write", "_as_integer")


def _without_the_views_frames(tb):
    """A traceback ending in the kernel's line, not in the view's code that
    a cell read or store raised in -- an index outside the array, a value
    numpy refuses -- as it did when numpy's own subscript raised there:
    launch's message names that line, and pdb.pm() goes to it."""
    last = None
    while tb is not None:
        code = tb.tb_frame.f_code
        if code.co_filename != __file__ or code.co_name not in _VIEW_FRAMES:
            last = tb
        tb = tb.tb_next
    if last is not None:
        last.tb_next = None


def _as_the_kernel_reads_them(values, numpy):
    """The arguments as the kernel is handed them: each numpy array, at any
    depth of lists and tuples, as a _Cells view of its memory -- one view
    per array, so that an array passed twice is one object still. A list is
    changed in place, as it is handed over as itself; a tuple is made again.

    Answers (values, put_back): put_back() puts each array back in the lists
    where the kernel left its view -- the caller's lists hold the caller's
    arrays after the launch, as a device's read-back leaves them."""
    cells = _kernel_array(numpy)
    views = {}                          # id(array) -> (array, its view)
    originals = {}                      # id(view) -> array
    lists = []

    def seen(value):
        kind = type(value)
        if kind is list:
            if any(value is other for other in lists):
                return value
            lists.append(value)
            for k, item in enumerate(value):
                converted = seen(item)
                if converted is not item:
                    value[k] = converted
            return value
        if kind is tuple:
            return tuple(seen(item) for item in value)
        if isinstance(value, numpy.ndarray) and not isinstance(value, cells):
            pair = views.get(id(value))
            if pair is None:
                pair = views[id(value)] = (value, value.view(cells))
                originals[id(pair[1])] = value
            return pair[1]
        return value

    def put_back():
        for sequence in lists:
            for k, item in enumerate(sequence):
                if isinstance(item, cells) and id(item) in originals:
                    sequence[k] = originals[id(item)]

    return [seen(value) for value in values], put_back


def _as_thing(value, writes):
    """An untyped parameter's value, or a list's or a tuple's element.

    A list is handed over as itself, so that what the kernel writes into it
    is there afterwards, as the device's copy is read back into it; its numpy
    scalars become the Python numbers that read-back would leave, and a
    device array its cells for the length of the launch (in `writes`, done
    once every argument has passed). A tuple cannot be written, so a new one
    is made.
    """
    value = _unbox(value)
    kind = type(value)
    if kind in (int, float, complex, bool):
        return value
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.ndarray):
        _array_dtype(value)
        return value
    if _is_device_array(value):
        return _device_cells(value)
    if kind is list:
        for k, item in enumerate(value):
            converted = _as_thing(item, writes)
            if converted is not item:
                writes.append((value, k, converted, item if _is_device_array(item) else None))
        return value
    if kind is tuple:
        return tuple(_as_thing(item, writes) for item in value)
    if kind is types.FunctionType:
        # On a device a function argument is transcoded by processlambda,
        # which reads bytecode and answers "not implemented" on the Pythons
        # this package supports.
        raise _Refused("not implemented")
    raise _Refused()


def _check_out(value, position):
    """Out given what nothing comes back into, refused as MarshalParameter
    refuses it: anything but an array, a device array or a list, and a
    read-only array."""
    numpy = sys.modules.get("numpy")
    array = numpy is not None and isinstance(value, numpy.ndarray) and value.ndim > 0
    if not (array or _is_device_array(value) or isinstance(value, list)):
        raise _Refused("Parameter %d is annotated Out and was given a %s, which nothing is copied "
                       "back into; Out is for an array or a list" % (position, _type_name(type(value))))
    if array and not value.flags.writeable:
        raise _Refused("Parameter %d is annotated Out and was given a read-only array, which is "
                       "never copied back; make it writeable, or remove Out" % position)


def _detached(value, copy, numpy):
    """An In list as a device sees it: never read back, and neither is what
    it holds -- its lists and tuples are new, and under arrays="copy" so are
    its arrays. A device array is its own memory, and stays itself."""
    if type(value) is list:
        return [_detached(item, copy, numpy) for item in value]
    if type(value) is tuple:
        return tuple(_detached(item, copy, numpy) for item in value)
    if copy and numpy is not None and isinstance(value, numpy.ndarray):
        return value.copy()
    return value


def _marshal(argtypes, values, directions, copy):
    """The values the function is called with, one per parameter, and the
    device arrays put in lists' places for the launch: (list, index, device
    array, cells), to put back."""
    numpy = sys.modules.get("numpy")
    writes = []
    passed = []
    detached = {}
    for k, (argtype, value) in enumerate(zip(argtypes, values)):
        try:
            if directions[k] == "out":
                _check_out(value, k + 1)
            elif directions[k] == "in" and type(value) is list:
                # Read back if any argument it is passed as is not In; one
                # copy for a list passed as In twice, which is one list there.
                if all(directions[j] == "in" for j in range(len(values)) if values[j] is value):
                    if id(value) not in detached:
                        detached[id(value)] = _detached(value, copy, numpy)
                    value = detached[id(value)]
            passed.append(_marshal_one(argtype, value, writes))
        except _Refused as refusal:
            if refusal.message is None:
                raise RuntimeError("Error marshalling parameter %d of the kernel : 1" % (k + 1)) from None
            raise RuntimeError("launch (marshalling): %s" % refusal.message) from None
    swapped = []
    for sequence, k, converted, device in writes:
        sequence[k] = converted
        if device is not None:
            swapped.append((sequence, k, device, converted))
    return passed, swapped


def _marshal_one(argtype, value, writes):
    value = _unbox(value)
    if argtype == "int":
        if not isinstance(value, int):
            raise _Refused()
        if not -_INT_MAX - 1 <= value <= _INT_MAX:
            raise _Refused("An argument for an `int` parameter does not fit in 32 bits")
        return int(value)
    if argtype == "double":
        if not isinstance(value, (int, float)):
            raise _Refused()
        return float(value)
    if argtype == "hybpython::pylong":
        if not isinstance(value, int):
            raise _Refused()
        return int(value)
    if argtype.startswith("hybpython::nparray<") and argtype.endswith(">"):
        wanted = _CELLS.get(argtype[len("hybpython::nparray<"):-1])
        if wanted is None:
            raise _Refused()
        if _is_device_array(value):
            cells = _device_cells(value)
            given = dtype_name(cells.dtype)
            if given != wanted:
                raise _Refused("A parameter annotated NDArray[%s] was given a device array of %s; make "
                               "it with device_array(a.astype(numpy.%s)), or change the annotation"
                               % (wanted, given, wanted))
            return cells
        numpy = sys.modules.get("numpy")
        if numpy is None or not isinstance(value, numpy.ndarray):
            raise _Refused("A parameter annotated NDArray[%s] was given a %s, not a numpy array"
                           % (wanted, type(value).__name__))
        given = _array_dtype(value)
        if given != wanted:
            raise _Refused("A parameter annotated NDArray[%s] was given an array of %s; convert it "
                           "with a.astype(numpy.%s), or change the annotation" % (wanted, given, wanted))
        return value
    if argtype == "hybpython::thing":
        return _as_thing(value, writes)
    raise _Refused()


# ---------------------------------------------------------------------------
# whether a kernel can reach a barrier
# ---------------------------------------------------------------------------

# Modules whose functions are not looked into: they cannot call syncthreads.
_OPAQUE_MODULES = ("numpy", "math", "cmath", "builtins", "random", "operator", "functools")
# Past this many functions looked into, the answer is "it may".
_MAX_WALK = 2000


def _module_of(value):
    return (getattr(value, "__module__", None) or "").split(".")[0]


def may_reach_barrier(function, *, include_shared=False):
    """Whether calling `function` may call syncthreads(), directly, through a
    device function, or in any way the code does not rule out.

    Conservative: a name spelled syncthreads anywhere in what is reachable is
    a yes, and so is a callable whose code cannot be looked into. A no is
    what lets a kernel run in a loop rather than on threads, and a wrong no
    would make every barrier in it a refusal, so when unsure the answer is
    yes. @parallel also rules out block-local shared memory, using the
    same walk through helpers and aliases.
    """
    barrier = _intrinsics.syncthreads
    seen = set()
    pending = [function]
    walked = 0
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if value is barrier or (include_shared and value is _intrinsics.shared):
            return True
        if isinstance(value, _intrinsics._Intrinsic):
            pending.append(value._func)
            continue
        if isinstance(value, types.MethodType):
            pending.append(value.__func__)
            continue
        if isinstance(value, types.FunctionType):
            if _module_of(value) in _OPAQUE_MODULES:
                continue
            walked += 1
            if walked > _MAX_WALK:
                return True
            for cell in value.__closure__ or ():
                try:
                    pending.append(cell.cell_contents)
                except ValueError:          # a cell not filled yet
                    pass
            for default in value.__defaults__ or ():
                pending.append(default)
            if _code_may_reach(value.__code__, value.__globals__, pending):
                return True
            continue
        if isinstance(value, (types.BuiltinFunctionType, types.ModuleType, type, int, float,
                              complex, bool, str, bytes, type(None))):
            continue
        if callable(value):
            if _module_of(type(value)) in _OPAQUE_MODULES:
                continue                  # a ufunc, numpy.float32, ...
            call = getattr(type(value), "__call__", None)
            if isinstance(call, types.FunctionType):
                pending.append(call)
                continue
            inner = getattr(value, "func", None)    # functools.partial
            if isinstance(inner, types.FunctionType):
                pending.append(inner)
                continue
            return True
    return False


def _code_may_reach(code, globals_, pending):
    """Whether a code object names syncthreads, queueing what else it names."""
    codes = [code]
    while codes:
        current = codes.pop()
        for name in current.co_names:
            # __syncthreads in a class body is mangled to _Class__syncthreads.
            if name == "syncthreads" or name.endswith("__syncthreads"):
                return True
        names = set(current.co_names)
        for name in names:
            value = globals_.get(name)
            if value is None:
                continue
            if isinstance(value, types.ModuleType):
                if _module_of(value) in _OPAQUE_MODULES:
                    continue
                # An attribute of it is named by the same code: module.helper.
                for attribute in names:
                    member = getattr(value, attribute, None)
                    if member is not None:
                        pending.append(member)
                continue
            pending.append(value)
        for constant in current.co_consts:
            if isinstance(constant, types.CodeType):
                codes.append(constant)
    return False


# ---------------------------------------------------------------------------
# a GPU thread, as the intrinsics see it
# ---------------------------------------------------------------------------


class _Block(object):
    """What the threads of one block share: its shared() arrays."""

    def __init__(self, index):
        self.index = index
        self.arrays = {}
        self.lock = threading.Lock()

    def shared(self, dtype, count, frame):
        # One array per call site, which is what a __shared__ declaration
        # is: the same for every thread of the block, wherever it is called
        # from, and new for the next block.
        key = (frame.f_code, frame.f_lasti)
        with self.lock:
            array = self.arrays.get(key)
            if array is None:
                import numpy

                array = numpy.zeros(count, dtype=dtype).view(_kernel_array(numpy))
                self.arrays[key] = array
        return array


class _GpuThread(object):
    """The GPU thread an OS thread is running: what intrinsics._device.thread
    holds while it does.

    On a thread a schedule started (`stoppable`), it also says whether that
    thread is running the kernel's own code -- where a launch given up may
    interrupt it (_stop) -- or the backend's: the scheduler, a barrier, the
    bookkeeping after the kernel, where nothing is interrupted, so that no
    event is left unset and no lock held.

    There is no lock between this thread and _stop, which an interruption
    could leave held: from Python 3.13 one is delivered as soon as a `with`
    statement's __enter__ returns, before the statement protects what it
    took. _stop raises only while `running` is up, with `sending` up around
    the test and the call; so once `running` is down and `sending` is not
    up, nothing more can come, and what was sent and has not landed yet is
    taken back. Each is one attribute, stored under the interpreter lock.
    """

    __slots__ = ("threadIdx", "blockIdx", "blockDim", "gridDim", "block", "slot", "launch",
                 "barrier", "stoppable", "running", "sending", "sent", "ident", "ended")

    def __init__(self, launch, slot, barrier, stoppable=False):
        self.launch = launch
        self.slot = slot
        self.barrier = barrier          # what syncthreads() does for this thread
        self.blockDim = launch.block
        self.gridDim = launch.grid
        self.threadIdx = (0, 0, 0)
        self.blockIdx = (0, 0, 0)
        self.block = None
        self.stoppable = stoppable
        self.running = False            # in the kernel's code
        self.sending = False            # _stop deciding whether to interrupt it
        self.sent = False               # interrupted, perhaps not delivered yet
        self.ident = None               # the OS thread's, once it has run the kernel
        self.ended = False              # the OS thread is past the backend's last line

    def enter(self):
        """This OS thread runs the kernel's code from here."""
        self.ident = threading.get_ident()
        self.running = True

    def leave(self):
        """This OS thread runs the backend's code from here: _stop leaves it
        alone, and an interruption sent while it was in the kernel's code and
        not delivered yet is taken back. One delivered here is caught, and
        leaving starts again; no other can follow it, `running` being down."""
        while True:
            try:
                self.running = False
                while self.sending:
                    time.sleep(0)
                if self.sent:
                    self.sent = False
                    _take_back(self.ident)
                return
            except _Aborted:
                continue

    def shared(self, dtype, count, frame):
        return self.block.shared(dtype, count, frame)

    def atomic_add(self, a, i, v):
        return self.launch.atomic_add(a, i, v)

    def syncthreads(self):
        self.barrier(self)

    def name(self):
        return "block %s thread %s" % (_coordinates(self.blockIdx), _coordinates(self.threadIdx))


def _coordinates(index):
    return "(%d, %d, %d)" % index


class _Aborted(BaseException):
    """Raised in a GPU thread's OS thread when the launch is given up: a
    KeyboardInterrupt in the caller, a debugger told to quit. In a parked
    thread by the barrier it is parked at; in one running the kernel's code,
    from outside (_stop). Not an Exception, so that `except Exception` in a
    kernel does not catch it."""


# PyThreadState_SetAsyncExc, as (send, take back), or False where it cannot
# be had; None until it is first asked for.
_ASYNC = None


def _async_exc():
    """CPython's PyThreadState_SetAsyncExc through ctypes: the thread id is an
    unsigned long from 3.7 on, and a C API call is made with the interpreter
    lock held, which PYFUNCTYPE does. None on an implementation, or a build,
    that does not have it: a launch given up then waits for its threads as it
    always has."""
    global _ASYNC
    if _ASYNC is None:
        _ASYNC = False
        try:
            import ctypes

            name = ("PyThreadState_SetAsyncExc", ctypes.pythonapi)
            send = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_ulong, ctypes.py_object)(name)
            # The same function, given NULL to take back what is pending.
            back = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p)(name)
        except Exception:               # noqa: BLE001 -- no ctypes, no pythonapi, no such symbol
            pass
        else:
            _ASYNC = (send, back)
    return _ASYNC or None


def _interrupt(ident):
    """_Aborted raised in the OS thread `ident` at its next bytecode -- not
    inside a call into C, which it finishes first. Whether it was sent."""
    calls = _async_exc()
    if calls is None:
        return False
    send, back = calls
    changed = send(ident, _Aborted)
    if changed > 1:
        # More than one thread state with that id: undone, as the C API's
        # documentation says to.
        back(ident, None)
        return False
    return changed == 1                 # 0: the thread is gone already


def _take_back(ident):
    calls = _async_exc()
    if calls is not None:
        calls[1](ident, None)


def _stop(launch, workers, gpus):
    """Wait for a schedule's OS threads to end, _STOP_WAIT seconds at most.

    When the launch is given up, each GPU thread still running the kernel's
    code is interrupted with _Aborted, again every _STOP_AGAIN seconds while
    it is still there, so that nothing touches the caller's arrays once launch
    has raised. A thread parked by the scheduler or waiting at a barrier is not
    interrupted: the stop has woken it, and it gives up by itself. One busy in
    a call into C past the deadline is left as it is, a daemon: it gets the
    interruption when the call returns, or stops at its next barrier.
    """
    deadline = time.monotonic() + _STOP_WAIT
    last = {}
    while True:
        # Each worker says when it is done, rather than is_alive() or join():
        # from Python 3.9 to 3.12 a KeyboardInterrupt that lands in join()
        # releases the joined thread's lock and marks it ended while it runs.
        # A worker whose start() was interrupted may not have an ident yet;
        # it gives up as soon as it runs, before the kernel.
        alive = [worker for worker, gpu in zip(workers, gpus)
                 if worker.ident is not None and not gpu.ended]
        now = time.monotonic()
        if not alive or now >= deadline:
            # And what threading does after a thread's last line, done.
            for worker, gpu in zip(workers, gpus):
                if gpu.ended:
                    worker.join(max(0.0, deadline - time.monotonic()))
            return
        if launch.stop is not None:
            for gpu in gpus:
                if not gpu.running or now - last.get(id(gpu), -_STOP_AGAIN) < _STOP_AGAIN:
                    continue
                # Up before `running` is looked at, down after the call: see
                # _GpuThread.
                gpu.sending = True
                try:
                    if gpu.running:
                        last[id(gpu)] = now
                        if _interrupt(gpu.ident):
                            gpu.sent = True
                finally:
                    gpu.sending = False
        if launch.stop is None:
            alive[0].join(deadline - now)       # closing: nothing to interrupt
        else:
            time.sleep(min(_STOP_AGAIN / 5, deadline - now))


def _ends_the_launch(exc):
    """An exception that stops the launch rather than one thread: Ctrl-C, exit,
    or quitting a debugger (bdb.BdbQuit) -- what nobody wants to see repeated
    for each of a thousand threads."""
    return (isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit, _Aborted))
            or type(exc).__name__ == "BdbQuit")


# ---------------------------------------------------------------------------
# the launch
# ---------------------------------------------------------------------------


class _Launch(object):
    def __init__(self, kernel, function, values, grid, block):
        self.kernel = kernel
        self.function = function
        self.values = values
        self.grid = grid
        self.block = block
        self.error = None               # (exception, blockIdx, threadIdx), the first
        self.stop = None                # an exception that ends the launch
        self.lock = threading.Lock()
        self.atomics = threading.Lock()

    def atomic_add(self, a, i, v):
        numpy = sys.modules.get("numpy")
        with self.atomics:
            old = a[i]
            if numpy is not None and isinstance(a, numpy.ndarray):
                if a.dtype == numpy.bool_:
                    raise TypeError("atomic_add on a bool array: the device traps on one")
                if isinstance(old, numpy.generic):
                    old = old.item()
                # As the device adds: the value crosses as a double and is
                # converted to the cell's type, (cell_t)v, then added in it.
                # The sum of two cells' values is exact here, and _store
                # rounds a float32 one, or wraps an integer one, as the
                # device does.
                v = float(v)
                if a.dtype.kind in "iu":
                    v = _as_integer(v, numpy)
                elif a.dtype == numpy.float32:
                    with numpy.errstate(over="ignore"):
                        v = float(numpy.float32(v))
                _store(a, i, old + v, numpy)
            else:
                a[i] = old + v
        return float(old)

    def record(self, exc, thread):
        """Keep the first exception a thread raised; the others run on."""
        if _ends_the_launch(exc):
            with self.lock:
                if self.stop is None:
                    self.stop = exc
            return
        tb = exc.__traceback__
        # The first entry is the frame that called the kernel, here.
        if tb is not None and tb.tb_frame.f_code.co_filename == __file__:
            exc.__traceback__ = tb.tb_next
        _without_the_views_frames(exc.__traceback__)
        with self.lock:
            if self.error is None:
                self.error = (exc, thread.blockIdx, thread.threadIdx)

    def call(self, thread):
        """Run one GPU thread to its end on this OS thread."""
        _intrinsics._device.thread = thread
        try:
            if not thread.stoppable:
                self.function(*self.values)
            else:
                try:
                    thread.enter()
                    self.function(*self.values)
                finally:
                    # Down at once, before leave() is called: an interruption
                    # can land as a function is entered, and from here none
                    # can be sent.
                    thread.running = False
                    thread.leave()
        except BaseException as exc:   # noqa: B902 -- every one is the kernel's to report
            self.record(exc, thread)
        finally:
            _intrinsics._device.thread = None


def _dims(numbers):
    return (numbers[0], numbers[1], numbers[2])


def _linear_to_xyz(k, dims):
    x = k % dims[0]
    y = (k // dims[0]) % dims[1]
    return (x, y, k // (dims[0] * dims[1]))


def _as_xyz(value, what):
    if isinstance(value, int):
        return (value, 0, 0)
    try:
        axes = tuple(int(v) for v in value)
    except TypeError:
        raise TypeError("hybridizer.python.only: a %s is an int or a tuple of up to three, "
                        "not %r" % (what, value)) from None
    if not 1 <= len(axes) <= 3:
        raise TypeError("hybridizer.python.only: a %s is an int or a tuple of up to three, "
                        "not %r" % (what, value))
    return axes + (0,) * (3 - len(axes))


class _Schedule(object):
    """Which GPU threads run, and in which order, from hybridizer.python's
    settings."""

    def __init__(self, grid, block):
        order = _settings.order
        if order not in ("ascending", "descending", "random"):
            raise ValueError('hybridizer.python.order is "ascending", "descending" or "random", '
                             'not %r' % (order,))
        self.order = order
        self.random = random.Random(_settings.seed)
        self.grid = grid
        self.block = block
        self.nblocks = grid[0] * grid[1] * grid[2]
        self.nthreads = block[0] * block[1] * block[2]
        only = _settings.only
        self.predicate = None
        self.chosen = None              # block -> set of threads, from a collection
        if only is None:
            pass
        elif callable(only):
            self.predicate = only
        else:
            chosen = {}
            for pair in only:
                try:
                    b, t = pair
                except (TypeError, ValueError):
                    raise TypeError("hybridizer.python.only: expected (block, thread) pairs, "
                                    "not %r" % (pair,)) from None
                chosen.setdefault(_as_xyz(b, "block"), set()).add(_as_xyz(t, "thread"))
            self.chosen = chosen

    def arrange(self, items):
        """`items` in this launch's order; a new draw each time for random."""
        items = list(items)
        if self.order == "descending":
            items.reverse()
        elif self.order == "random":
            self.random.shuffle(items)
        return items

    def blocks(self):
        """The blocks to run, in order, each with its threads in order."""
        if self.chosen is not None:
            inside = [b for b in self.chosen
                      if all(0 <= b[a] < self.grid[a] for a in range(3))]
            linear = sorted(b[0] + self.grid[0] * (b[1] + self.grid[1] * b[2]) for b in inside)
            numbers = self.arrange(linear)
        elif self.order == "random":
            numbers = self.arrange(range(self.nblocks))
        elif self.order == "descending":
            numbers = range(self.nblocks - 1, -1, -1)
        else:
            numbers = range(self.nblocks)
        every = [_linear_to_xyz(t, self.block) for t in range(self.nthreads)]
        for k in numbers:
            index = _linear_to_xyz(k, self.grid)
            threads = every
            if self.chosen is not None:
                wanted = self.chosen[index]
                threads = [t for t in threads if t in wanted]
            elif self.predicate is not None:
                threads = [t for t in threads if self.predicate(index, t)]
            if threads:
                yield index, threads

    def most_threads(self):
        """The most threads any block runs, which is how many OS threads the
        block needs."""
        if self.chosen is not None:
            inside = [len([t for t in ts if all(0 <= t[a] < self.block[a] for a in range(3))])
                      for ts in self.chosen.values()]
            return max(inside) if inside else 0
        return self.nthreads


def _run_in_a_loop(launch, schedule):
    """Each GPU thread called in turn, on the calling thread."""
    def barrier(thread):
        # Reached only in a block of one thread, where a barrier waits for
        # nobody; a block of more than one runs on threads. Anything else is
        # a kernel that reached syncthreads() where its code says it cannot.
        if len(threads) > 1:
            raise RuntimeError("python backend: syncthreads() was reached in kernel %s, which was "
                               "judged unable to reach one; please report this"
                               % launch.kernel.get("kernelname"))

    thread = _GpuThread(launch, 0, barrier)
    for index, threads in schedule.blocks():
        thread.blockIdx = index
        thread.block = _Block(index)
        for t in schedule.arrange(threads):
            thread.threadIdx = t
            launch.call(thread)
            if launch.stop is not None:
                return


class _TakingTurns(object):
    """One OS thread per GPU thread of a block, only one running at a time.

    The threads run in the schedule's order; the one running hands over to
    the next when it reaches syncthreads() -- where it is parked until every
    thread still alive has reached it too -- or when it ends. Once every
    thread alive is parked, the barrier opens and they run again, in a new
    round. A thread that ended, raising or not, is not waited for, so one
    that raises before a barrier stalls nobody.

    The OS threads outlive a block: thread k runs the k-th GPU thread of each
    block in turn, and is renamed after it each time.
    """

    READY, PARKED, DONE = 0, 1, 2

    def __init__(self, launch, schedule, count):
        self.launch = launch
        self.schedule = schedule
        self.lock = threading.Lock()
        self.turn = [threading.Event() for _ in range(count)]
        self.block_done = threading.Event()
        self.closing = False
        self.gpu = [_GpuThread(launch, k, self.barrier, stoppable=True) for k in range(count)]
        self.state = [self.DONE] * count
        self.round = []
        self.position = 0
        self.workers = []

    def run(self):
        try:
            # Started here, under the finally below, so that an interrupt
            # while they start leaves none of them waiting for ever.
            tracer = sys.gettrace() if getattr(threading, "_trace_hook", None) is None else None
            for k in range(len(self.gpu)):
                worker = threading.Thread(target=self._work, args=(k, tracer), daemon=True,
                                          name="hybridizer python backend %d" % k)
                worker.start()
                self.workers.append(worker)
            for index, threads in self.schedule.blocks():
                block = _Block(index)
                for k, t in enumerate(threads):
                    gpu = self.gpu[k]
                    gpu.blockIdx, gpu.threadIdx, gpu.block = index, t, block
                with self.lock:
                    self.state = [self.READY] * len(threads) + [self.DONE] * (len(self.gpu) - len(threads))
                    self.round = self.schedule.arrange(range(len(threads)))
                    self.position = 0
                    self.block_done.clear()
                self.turn[self.round[0]].set()
                # With a timeout, so that Ctrl-C reaches this thread.
                while not self.block_done.wait(0.25):
                    pass
                if self.launch.stop is not None:
                    return
        except BaseException:
            self.launch.stop = self.launch.stop or _Aborted()
            raise
        finally:
            self.closing = True
            for event in self.turn:
                event.set()
            # Parked, a worker wakes to close or to give up; the one running
            # the kernel's code when the launch is given up is interrupted.
            _stop(self.launch, self.workers, self.gpu)

    def _work(self, k, tracer):
        if tracer is not None:
            # The caller is being debugged: so is this thread, the way a
            # debugger traces the thread it was started on.
            sys.settrace(tracer)
        turn = self.turn[k]
        try:
            while True:
                turn.wait()
                if self.closing:
                    return
                turn.clear()
                if self.launch.stop is not None:
                    continue            # given up: nothing more runs, wait to close
                gpu = self.gpu[k]
                threading.current_thread().name = gpu.name()
                self.launch.call(gpu)
                self._pass(k, self.DONE)
        finally:
            self.gpu[k].ended = True

    def barrier(self, gpu):
        k = gpu.slot
        gpu.leave()
        self._pass(k, self.PARKED)
        self.turn[k].wait()
        if self.closing or self.launch.stop is not None:
            # Left set, so that _work sees it too.
            gpu.enter()
            raise _Aborted()
        self.turn[k].clear()
        gpu.enter()

    def _pass(self, k, state):
        """Thread k parks or ends; the next to run is given the turn."""
        with self.lock:
            self.state[k] = state
            nxt = None
            if self.launch.stop is None:
                while self.position < len(self.round):
                    candidate = self.round[self.position]
                    if self.state[candidate] == self.READY:
                        nxt = candidate
                        break
                    self.position += 1
                if nxt is None:
                    parked = [s for s, st in enumerate(self.state) if st == self.PARKED]
                    if parked:
                        for s in parked:
                            self.state[s] = self.READY
                        self.round = self.schedule.arrange(parked)
                        self.position = 0
                        nxt = self.round[0]
        if nxt is None:
            if self.launch.stop is not None:
                for s, st in enumerate(self.state):
                    if st == self.PARKED:
                        self.turn[s].set()
            self.block_done.set()
        else:
            self.turn[nxt].set()


class _FreeRunning(object):
    """The threads of a block all at once, with a barrier that waits for the
    threads still alive."""

    def __init__(self, launch, schedule):
        self.launch = launch
        self.schedule = schedule
        self.cond = threading.Condition()
        self.started = threading.Event()

    def run(self):
        before = sys.getswitchinterval()
        sys.setswitchinterval(_FREE_SWITCH)
        tracer = sys.gettrace() if getattr(threading, "_trace_hook", None) is None else None
        workers, gpus = [], []
        try:
            for index, threads in self.schedule.blocks():
                block = _Block(index)
                self.alive = len(threads)
                self.arrived = 0
                self.generation = 0
                self.finished = threading.Event()
                self.started.clear()
                workers, gpus = [], []
                for k, t in enumerate(threads):
                    gpu = _GpuThread(self.launch, k, self.barrier, stoppable=True)
                    gpu.blockIdx, gpu.threadIdx, gpu.block = index, t, block
                    gpus.append(gpu)
                    workers.append(threading.Thread(target=self._work, args=(gpu, tracer),
                                                    name=gpu.name(), daemon=True))
                for worker in self.schedule.arrange(workers):
                    worker.start()
                # Start the whole block before CPU-bound kernels can compete
                # with the caller for the interpreter lock.
                self.started.set()
                # Waited for with an event, not join(): see _stop. A thread
                # that ends the launch -- a debugger told to quit -- stops
                # the others too.
                while not self.finished.wait(0.25) and self.launch.stop is None:
                    pass
                if self.launch.stop is not None:
                    self._give_up(workers, gpus)
                    return
                for worker in workers:
                    worker.join()
        except BaseException:
            self.launch.stop = self.launch.stop or _Aborted()
            self._give_up(workers, gpus)
            raise
        finally:
            sys.setswitchinterval(before)

    def _give_up(self, workers, gpus):
        """The threads waiting at the barrier woken to give up, those in the
        kernel's code interrupted, and all of them waited for."""
        self.started.set()
        with self.cond:
            self.cond.notify_all()
        _stop(self.launch, workers, gpus)

    def _work(self, gpu, tracer):
        try:
            if tracer is not None:
                sys.settrace(tracer)
            try:
                self.started.wait()
                if self.launch.stop is None:    # else started as the launch was given up
                    self.launch.call(gpu)
            finally:
                with self.cond:
                    self.alive -= 1
                    if self.arrived and self.arrived >= self.alive:
                        self._open()
                    if self.alive == 0 or self.launch.stop is not None:
                        self.finished.set()
        finally:
            gpu.ended = True

    def _open(self):
        self.arrived = 0
        self.generation += 1
        self.cond.notify_all()

    def barrier(self, gpu):
        gpu.leave()
        given_up = False
        with self.cond:
            # Checked on the way in as well as while waiting: once the others
            # have stopped, the last ones would open the barrier for each
            # other for ever.
            if self.launch.stop is not None:
                given_up = True
            else:
                generation = self.generation
                self.arrived += 1
                if self.arrived >= self.alive:
                    self._open()
                while generation == self.generation:
                    if self.launch.stop is not None:
                        given_up = True
                        break
                    self.cond.wait(0.25)
        gpu.enter()
        if given_up:
            raise _Aborted()


def launch(args, kwargs):
    """hybridizer.launch under the python backend; the same arguments, the
    same refusals, the same kernel dict answered."""
    if len(args) < _FIXED:
        raise TypeError("launch(hc, gridx, gridy, gridz, blockx, blocky, blockz, shared, stream, "
                        "*kernelargs) takes at least %d arguments, %d given" % (_FIXED, len(args)))
    copy = _arrays_keyword(kwargs)
    kernel = args[0]
    function = _kernel_function(kernel, "launch")
    numbers = []
    for k, name in enumerate(_LAUNCH_INTEGERS):
        handle = (name == "stream")
        numbers.append(_launch_integer(args[k + 1], name, -2 ** 63 if handle else 0,
                                       2 ** 63 - 1 if handle else _INT_MAX))
    grid, block = _dims(numbers[0:3]), _dims(numbers[3:6])

    argtypes = kernel.get("argtypes")
    if not isinstance(argtypes, list):
        code = getattr(function, "__code__", None)
        count = code.co_argcount if code is not None else len(args) - _FIXED
        argtypes = ["hybpython::thing"] * count
    given = len(args) - _FIXED
    if given != len(argtypes):
        raise TypeError("launch: kernel '%s' takes %d argument(s), %d given"
                        % (kernel["kernelname"], len(argtypes), given))
    if given > _MAX_PARAMS:
        raise ValueError("launch: a kernel can take at most %d arguments" % _MAX_PARAMS)
    # Compiled, by this backend or a GPU's -- which is what a GPU would ask.
    if not any(key in kernel for key in ("boundscheck", "binary", "cubin")):
        raise RuntimeError("launch: kernel '%s' has not been linked -- call compile on it first; the "
                           "python backend has nothing to compile, but a GPU would refuse it too"
                           % kernel["kernelname"])
    if 0 in grid or 0 in block:
        raise RuntimeError("launch: the launch was refused: a grid or a block with no thread; "
                           "check the grid and block dimensions against the device's limits")
    if block[0] * block[1] * block[2] > _MAX_BLOCK:
        raise RuntimeError("launch: the launch was refused: a block of %d threads, where a GPU "
                           "takes at most %d; check the grid and block dimensions against the "
                           "device's limits" % (block[0] * block[1] * block[2], _MAX_BLOCK))

    # Which way each parameter goes. A dict without them -- a kernel the
    # transcoder refused, one made before the key existed -- goes both ways
    # everywhere, as it does on a device.
    directions = kernel.get("argdirections")
    if not isinstance(directions, list) or len(directions) != len(argtypes):
        directions = ["inout"] * len(argtypes)
    values, swapped = _marshal(argtypes, args[_FIXED:], directions, copy)
    held = set(id(value._cells) for value in args[_FIXED:] if isinstance(value, _settings.DeviceArray))
    schedule = _Schedule(grid, block)
    run = _Launch(kernel, function, values, grid, block)

    previous = getattr(_intrinsics._device, "thread", None)
    put_back = None
    try:
        with _arrays_as_a_device_sees_them(values, copy, directions, held):
            numpy = sys.modules.get("numpy")
            if numpy is not None:
                run.values, put_back = _as_the_kernel_reads_them(values, numpy)
            if _settings.free_running:
                _FreeRunning(run, schedule).run()
            elif schedule.most_threads() <= 1 or not may_reach_barrier(function):
                _run_in_a_loop(run, schedule)
            else:
                _TakingTurns(run, schedule, schedule.most_threads()).run()
    finally:
        _intrinsics._device.thread = previous
        # An array in a list is itself again, not the kernel's view of it,
        # and a device array is itself again, as a device's read-back leaves
        # them, unless the kernel stored something else there.
        if put_back is not None:
            put_back()
        for sequence, k, device, cells in swapped:
            if sequence[k] is cells:
                sequence[k] = device

    if run.stop is not None:
        if isinstance(run.stop, _Aborted):
            raise KeyboardInterrupt
        raise run.stop
    if run.error is not None:
        _raise_as_the_device_does(kernel, *run.error)
    return kernel


# ---------------------------------------------------------------------------
# what a thread raised
# ---------------------------------------------------------------------------

_NUMPY_INDEX = re.compile(r"index (-?\d+) is out of bounds for axis (\d+) with size (\d+)")


def _raise_as_the_device_does(kernel, exc, block, thread):
    """Raise what the first thread raised, as launch raises it after a device.

    A builtin exception keeps its type and its traceback -- the kernel's own
    lines, which is where pdb.pm() goes -- and its message gains where it
    came from, as the device's does: the kernel, the thread, the function and
    the line. Any other class is a RuntimeError naming it, as on a device,
    which has no module to find it in; the exception itself is its cause.
    """
    tb = exc.__traceback__
    function, filename, line = "?", "?", 0
    while tb is not None:
        function, filename, line = tb.tb_frame.f_code.co_name, tb.tb_frame.f_code.co_filename, tb.tb_lineno
        tb = tb.tb_next
    where = "raised in kernel %s by thread %s of block %s, in %s, %s line %d" % (
        kernel.get("kernelname"), _coordinates(thread), _coordinates(block), function, filename, line)

    if len(exc.args) == 1 and isinstance(exc.args[0], str):
        message = exc.args[0]
    elif not exc.args:
        message = ""
    else:
        message = str(exc)
    if isinstance(exc, IndexError):
        # numpy's words, after the device's, which name the axis.
        found = _NUMPY_INDEX.search(message)
        if found is not None:
            message = "index out of bounds on axis %s of an array: %s" % (found.group(2), message)
    text = "%s (%s)" % (message, where) if message else where

    kind = type(exc)
    if getattr(builtins, kind.__name__, None) is not kind:
        error = RuntimeError("%s: %s" % (kind.__name__, text))
        raise error from exc
    exc.args = (text,)
    if where not in str(exc):
        try:
            error = kind(text)
        except Exception:               # noqa: BLE001 -- a type that takes other arguments
            raise exc from None
        raise error from exc
    raise exc
