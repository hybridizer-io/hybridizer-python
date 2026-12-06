# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The surface a kernel is written against: thread indices, barriers, shared
memory, atomics, and In and Out for which way a parameter goes. Importable as
hybridizer.threadIdx and so on.

A kernel reaches CUDA's own names through intrinsics -- declarations that say
"this Python name is that C++ name", so the transcoder emits the C++ one
instead of trying to transcode a body. The convention needs two attributes on
the declared object:

    __hybrid_cuda__intrinsic_function__   the C++ name to emit
    __hybrid_cuda__func__                 a function whose return annotation
                                          gives the type the call comes out as

Nothing said so. Setting only the first one -- the one whose name tells you
what it is for -- left the second absent and segfaulted the interpreter at
transcode. The decorators below set both, which is the whole reason this
module exists rather than living in everyone's own file.

    from hybridizer import threadIdx, blockDim, blockIdx, syncthreads

    def kernel(out):
        i = threadIdx.x + blockDim.x * blockIdx.x
        out[i] = i
        syncthreads()

On the host these names do something harmless, so that a kernel also runs as
ordinary Python: syncthreads() does nothing and threadIdx.x reads 0. Under a
launch of the python backend (hybridizer.python) they are the real thing for
the GPU thread being run -- its indices, its block's barrier and shared
memory, an indivisible add -- and outside one they go back to that.
"""

import sys
import threading

__all__ = [
    "atomic_add",
    "intrinsic",
    "intrinsic_type",
    "shared",
    "threadIdx",
    "blockIdx",
    "blockDim",
    "gridDim",
    "syncthreads",
    "__syncthreads",
    "In",
    "Out",
]


def _spelling(cppname, spellings):
    """What the transcoder reads an intrinsic's name from.

    The name itself when it is the same for every target; otherwise a dict
    from target to name, with "*" for every target not listed. The transcoder
    refuses a call for a target the dict gives no name for.
    """
    if not spellings:
        if not isinstance(cppname, str):
            raise TypeError("an intrinsic needs its C++ name, a str")
        return cppname
    for target, name in spellings.items():
        if not isinstance(name, str):
            raise TypeError("the spelling for %s must be a str" % target)
    names = dict(spellings)
    if cppname is not None:
        names["*"] = cppname
    return names


def intrinsic(cppname, returns=None, **spellings):
    """Declare a function as a device intrinsic emitted as `cppname`.

    `returns` is the Python type the call comes out as, or None for a call
    that returns nothing -- which the transcoder reads as C++ `void`.

    A target that spells it differently is named by keyword, and `cppname`
    is then the spelling for every other target, or None for there being
    none:

        @intrinsic("atomicAdd", returns=float, metal="hyb_atomic_add")

    The decorated function's own body is never transcoded. Give it one anyway,
    so that importing this module and running the kernel on the host does
    something harmless rather than raising.
    """
    def decorate(func):
        # The transcoder reads the return type off the annotations of the
        # function named here, so the annotation has to be set whether or not
        # the author wrote one in the signature.
        func.__annotations__ = dict(getattr(func, "__annotations__", {}))
        func.__annotations__["return"] = returns

        holder = _Intrinsic(_spelling(cppname, spellings), func)
        return holder
    return decorate


class _Intrinsic(object):
    """What a declared intrinsic is: a callable carrying the two attributes.

    Callable so that a kernel reads the same in ordinary Python as it does on
    the device -- the body does whatever the author wrote, which for a barrier
    is nothing.
    """

    def __init__(self, cppname, func):
        self.__hybrid_cuda__intrinsic_function__ = cppname
        self.__hybrid_cuda__func__ = func
        self._func = func
        self.__name__ = getattr(func, "__name__", str(cppname))
        self.__doc__ = getattr(func, "__doc__", None)

    def __call__(self, *args, **kwargs):
        return self._func(*args, **kwargs)


def intrinsic_type(cppname, **spellings):
    """Declare a class as a device intrinsic *type*, emitted as `cppname`.

    This is how threadIdx and its siblings work: the attribute access
    threadIdx.x is emitted as threadIdx.x rather than resolved as a Python
    attribute. A type needs only the one attribute -- there is no call, so
    there is no return type to read.
    """
    def decorate(cls):
        setattr(cls, "__hybrid_cuda__intrinsic_type__", _spelling(cppname, spellings))
        return cls
    return decorate


# --- the GPU thread the python backend is running ---------------------------
#
# The python backend (hybridizer/_interpreter.py) runs a kernel by calling the
# function once per GPU thread. While it does, _device.thread on the OS thread
# doing it is that GPU thread: its indices, its block, its launch. Everywhere
# else it is absent, and every name below behaves as it always has on the
# host. A thread-local and not a module global, because the backend's
# free-running mode runs a block's GPU threads on concurrent OS threads.
_device = threading.local()


def _running():
    """The GPU thread being run on this OS thread, or None."""
    return getattr(_device, "thread", None)


class _Index(object):
    """threadIdx.x and its siblings, as the class attribute they are read as.

    A descriptor in the class's dict, so that the class itself stays a plain
    class -- its type, its name and its annotations are what the transcoder
    reads (Transcoder::GetAttributeType), and none of them changes. Read on the
    host it answers what the attribute always held; read by a GPU thread the
    python backend is running, that thread's index.
    """

    __slots__ = ("_name", "_axis", "_host")

    def __init__(self, name, axis, host):
        self._name = name      # "threadIdx": which of the four
        self._axis = axis      # 0, 1, 2 for x, y, z
        self._host = host      # what ordinary Python reads

    def __get__(self, instance, owner=None):
        thread = getattr(_device, "thread", None)
        if thread is None:
            return self._host
        return getattr(thread, self._name)[self._axis]


# --- the thread and block indices -----------------------------------------
#
# The annotations are what the transcoder types the attribute by, and the
# zeros are what reading one in ordinary Python gives: a single thread, which
# is the honest host-side answer.


@intrinsic_type("threadIdx")
class threadIdx(object):
    x: int = _Index("threadIdx", 0, 0)
    y: int = _Index("threadIdx", 1, 0)
    z: int = _Index("threadIdx", 2, 0)


@intrinsic_type("blockIdx")
class blockIdx(object):
    x: int = _Index("blockIdx", 0, 0)
    y: int = _Index("blockIdx", 1, 0)
    z: int = _Index("blockIdx", 2, 0)


@intrinsic_type("blockDim")
class blockDim(object):
    x: int = _Index("blockDim", 0, 1)
    y: int = _Index("blockDim", 1, 1)
    z: int = _Index("blockDim", 2, 1)


@intrinsic_type("gridDim")
class gridDim(object):
    x: int = _Index("gridDim", 0, 1)
    y: int = _Index("gridDim", 1, 1)
    z: int = _Index("gridDim", 2, 1)


# --- shared memory ---------------------------------------------------------


def shared(dtype, count):
    """A block-wide array of `count` elements of `dtype`, in shared memory.

        from hybridizer import blockDim, shared, syncthreads, threadIdx

        def reduce(out, a):
            buf = shared(numpy.float64, 256)
            i = threadIdx.x
            buf[i] = a[i]
            syncthreads()
            ...

    `dtype` is a numpy scalar type -- numpy.float64, numpy.int32 and the rest
    of what a kernel can hold -- because numpy's is already the vocabulary this
    front end uses for array elements, and a second one for shared memory would
    mean two names for every type.

    `count` has to be an integer literal. __shared__ is a declaration with a
    compile-time size, and the kernel is generated before anything knows what a
    launch will ask for, so a variable size is refused by name rather than
    guessed at.

    It also has to be the whole right-hand side of an assignment to a plain
    name. The declaration has to be emitted as a statement ahead of whatever
    uses it, and that assignment is the only place the transcoder knows where
    the statement begins -- the same restriction a list literal and a slice
    have.

    .NET spells this `SharedMemoryAllocator<T> a;` then `a.allocate(n)`, in two
    steps, because C# needs a generic instance to carry T. Python has no
    generics, so the dance would be importing a limitation rather than matching
    a design.

    Called on the host it returns a numpy array of zeros, so a kernel run as
    ordinary Python computes the single-thread answer rather than raising --
    which is what threadIdx.x reading 0 is for as well. Under the python
    backend it is the block's array for this call site: the same one for
    every thread of the block, zeros when the block starts.
    """
    thread = getattr(_device, "thread", None)
    if thread is not None:
        return thread.shared(dtype, count, sys._getframe(1))

    import numpy

    return numpy.zeros(count, dtype=dtype)


# --- atomics ---------------------------------------------------------------


@intrinsic("hybpython::atomic_add", returns=float)
def atomic_add(a, i, v):
    """Add `v` to `a[i]` indivisibly, and answer what `a[i]` was before.

        from hybridizer import atomic_add, blockDim, blockIdx, threadIdx

        def histogram(counts, values):
            k = threadIdx.x + blockDim.x * blockIdx.x
            atomic_add(counts, int(values[k]), 1.0)

    Two threads doing `counts[b] = counts[b] + 1` lose one of the two
    increments; this does not. It is what a histogram, a scatter and a
    reduction that finishes on the device are all written with -- and until
    it existed, a block could fold through shared memory but the per-block
    results had to come back to the host to be summed.

    The answer is the old value, as CUDA's atomicAdd answers it, which is how
    a thread claims a slot of its own:

        slot = int(atomic_add(counter, 0, 1.0))
        out[slot] = something

    `a` has to be a one-axis array. Every dtype a kernel can hold works, the
    narrow integers included -- CUDA has no atomic below 32 bits, so those go
    through a compare-and-swap on the word that contains the cell. A bool
    array traps, which is the kernel's way of refusing: numpy refuses `+=`
    on one too.

    The value crosses as a float and the answer comes back as one. The add
    happens in the cell's own type and is exact; it is the answer for an
    int64 cell past 2**53 that is rounded.

    On the host this is an ordinary read-modify-write, which is the right
    answer for the one thread ordinary Python has -- the same reason
    threadIdx.x reads 0 and shared() returns zeros. Under the python backend
    it is indivisible, whatever the schedule.
    """
    thread = getattr(_device, "thread", None)
    if thread is not None:
        return thread.atomic_add(a, i, v)
    old = a[i]
    a[i] = old + v
    return float(old)


# --- barriers --------------------------------------------------------------


@intrinsic("__syncthreads", returns=None)
def syncthreads():
    """Wait until every thread in the block has reached this point.

    On the host this does nothing, which is correct for one thread. Under the
    python backend it is the block's barrier.
    """
    thread = getattr(_device, "thread", None)
    if thread is not None:
        thread.syncthreads()
    return None


# CUDA spells it with the leading underscores. Both names are exported, but
# prefer `syncthreads`: a name beginning with two underscores is mangled inside
# a class body, so `__syncthreads()` in a kernel written as a method would
# become _ClassName__syncthreads and resolve to nothing.
__syncthreads = syncthreads


# --- which way a parameter goes --------------------------------------------


class _Direction(object):
    """What `In` and `Out` are: a marker read off a parameter's annotation.

        from hybridizer import In, Out

        def saxpy(n: int, a: float, x: In[NDArray[numpy.float64]], y: Out):
            ...

    C#'s [In] and [Out], in an annotation. With launch(..., arrays="copy"),
    an `In` array is copied to the device and not back, an `Out` array is
    allocated there and only copied back; a parameter with neither goes both
    ways, as before. In the default arrays="map" nothing is copied, so the
    direction changes no transfer. A store into an `In` parameter in the body
    is refused when the kernel is transcoded.

    The transcoder reads the annotation from the source, by name, the way it
    reads NDArray[...]: what this object does at run time does not matter to
    it, and under `from __future__ import annotations` it is never even
    evaluated. It only has to exist, and to take a subscript when the
    function is defined, so that the kernel can still be called as ordinary
    Python.
    """

    def __init__(self, name):
        self._name = name

    def __getitem__(self, annotation):
        return _Directed(self, annotation)

    def __repr__(self):
        return "hybridizer." + self._name


class _Directed(object):
    """`In[NDArray[numpy.float64]]` once evaluated: the direction and the
    annotation it wraps, kept for whoever reads __annotations__."""

    def __init__(self, direction, annotation):
        self.direction = direction
        self.annotation = annotation

    def __repr__(self):
        return "%r[%r]" % (self.direction, self.annotation)


In = _Direction("In")
Out = _Direction("Out")
