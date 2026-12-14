# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""What only the python backend has: how strict it is, and how it schedules.

The python backend runs a kernel on the host, in this interpreter, by calling
the original Python function once per GPU thread -- with threadIdx and its
siblings, syncthreads(), shared() and atomic_add() behaving as they do on a
device. It is hundreds of times slower than a GPU, and is there for two
things: running kernels on a machine with no usable GPU, and debugging a
kernel with ordinary Python tools (pdb, an IDE), down to choosing how its
threads are scheduled.

    import hybridizer
    import hybridizer.python

    hybridizer.init("python")                   # or HYBRIDIZER_BACKEND=python
    hc = hybridizer.processfunction(kernel)     # still transcoded: see `strict`
    hybridizer.launch(hc, 4, 1, 1, 256, 1, 1, 0, 0, n, a, out)

    with hybridizer.python.options(order="random", seed=7):
        hybridizer.launch(hc, ...)

It is never chosen for you, even when no GPU is usable: falling back without
a word to something this slow would be a trap.

It checks the algorithm and its threading, not the generated code. The
kernel runs with Python's semantics, the device with the transcoder's, except
at an array's cells: the kernel is handed a view of each array whose cells
read as the double or the integer the device computes with, not numpy's
scalar, and store a number converted as C converts it -- an integer cell
wraps, a float32 cell rounds, past its range to an infinity -- whichever
numpy is installed. Elsewhere integers are unbounded here and 64 bits there,
so a division or a comparison past 2**63 still differs; a division by zero
or an index outside its array raises here and does something else there; an
exception ends a thread here where a device thread carries on from the
caller. A kernel that runs here can still fail to compile for a GPU, or give
another answer there: docs/architecture.md lists what differs.

The settings below are read by each launch, so they can be changed between
launches; options() changes some for the length of a `with` block.

    strict        True, False or None (the default): None reads
                  HYBRIDIZER_PYTHON_STRICT, which is on unless it is 0, false,
                  no or off. Strict, processfunction refuses what the
                  transcoder refuses, as under a GPU backend, so that a kernel
                  that runs here is one that can ship. Not strict, a refusal is
                  a TranscodeWarning carrying the transcoder's message, and the
                  kernel dict is marked target "python": it runs here, and
                  compile and launch under a GPU backend refuse it by name.

    order         "ascending" (the default), "descending" or "random": the
                  order the blocks are run in, and the threads of a block.
    seed          the seed of "random", 0 by default. A run is reproducible
                  in every order.

    free_running  False (the default): the GPU threads of a block take turns,
                  one at a time, switching only at syncthreads() and when a
                  thread ends -- so a breakpoint stops one thread while the
                  others are parked, and two runs do the same thing. True: the
                  threads of a block are real OS threads running at once, and
                  the interpreter uses a short switch interval to shake out
                  races (10 microseconds, or 1 millisecond on Windows).
                  Blocks still run one after the other.

    only          None (the default), or the GPU threads to run, the others
                  never starting: a function (block, thread) -> bool, or a
                  collection of (block, thread) pairs. A block or a thread is
                  an (x, y, z) tuple; a shorter tuple or an int leaves the
                  missing axes at 0. A barrier then waits for the threads that
                  run, and only those: what the others would have written to
                  shared memory or to the arrays before it is not there.

A kernel that calls syncthreads(), itself or through a device function, runs
one Python thread per GPU thread of a block, one block at a time, named after
its block and thread -- "block (0, 0, 0) thread (5, 0, 0)" -- so a debugger
shows which is which. One that cannot reach syncthreads() runs in a plain loop
on the calling thread, which is faster and simpler to step through. The
check is made on the code, and when it cannot tell, threads are used.

An exception in a kernel is what it is on a device: the first thread to raise
is recorded, the others run on, and launch raises it once they are done, with
which thread raised and where in the message. Its traceback is the thread's,
so it points at the kernel's lines, and pdb.pm() goes there.

In and Out mean here what they mean on a device. Under arrays="copy" an In
array, or a read-only one, is an input: the kernel is handed a copy of its
own, which is not brought back, unless a view of the same memory passed for
a parameter that is neither comes back. An Out array is handed over as
itself, so the kernel sees what it held, where a device would not have sent
it. An In list is not read back, in either mode. Out given what cannot come
back -- a number, a tuple, a read-only array -- is refused by launch in the
extension's words.

device_array(a) under this backend makes a DeviceArray of this module: a's
cells copied once into memory of the host's own, which is this backend's
device memory, with the extension's DeviceArray's attributes and methods;
device_empty(shape, dtype) makes one with nothing copied into it.
Each backend's device arrays are refused by the other's launch.

Ctrl-C during a launch stops it: every GPU thread still running the kernel's
code on an OS thread is interrupted where it is, and launch waits for them,
a second at most, before it raises KeyboardInterrupt, so that nothing writes
into the arrays afterwards. One busy in a long call into C past that second
is left to finish the call, and is interrupted when it returns.
"""

import contextlib

__all__ = ["DeviceArray", "TranscodeWarning", "free_running", "only", "options",
           "order", "seed", "strict"]


class TranscodeWarning(UserWarning):
    """A kernel the transcoder refused, kept for the python backend because
    hybridizer.python.strict is off. The message is the transcoder's."""


class DeviceArray(object):
    """What hybridizer.device_array(a) and device_empty(shape, dtype) make
    under the python backend.

    a's cells copied once, contiguous and in C order, into a numpy array of
    the host's own -- this backend's device memory is the host's -- with the
    attributes and methods of hybridizer.DeviceArray, and their meaning: a
    snapshot, which launch hands to the kernel as it is, in either arrays=
    mode and whatever In or Out say, so that what one launch writes is there
    for the next; to_host() is a new numpy array, copy_from(a) writes it again
    from an array of the same shape and dtype, free() lets the memory go.

    It is not a hybridizer.DeviceArray, which is the extension's own type and
    cannot be derived from. A GPU backend's launch refuses it, and this
    backend's launch refuses theirs, each saying why: their memory is not the
    same. Its methods need no backend, and work whichever one is in use.
    """

    __slots__ = ("_cells", "_shape", "_dtype", "_nbytes")

    backend = "python"
    device = 0

    def __new__(cls, *args, **kwargs):
        raise TypeError("cannot create 'hybridizer.python.DeviceArray' instances; "
                        "hybridizer.device_array(a) and device_empty() make them")

    @classmethod
    def _holding(cls, cells):
        array = object.__new__(cls)
        array._cells = cells
        array._shape = cells.shape
        array._dtype = cells.dtype
        array._nbytes = cells.nbytes
        return array

    shape = property(lambda self: self._shape, doc="The shape of the array it was made from.")
    dtype = property(lambda self: self._dtype, doc="The numpy dtype of its cells.")
    ndim = property(lambda self: len(self._shape), doc="The number of axes.")
    nbytes = property(lambda self: self._nbytes, doc="The bytes it holds.")

    def _usable(self, where):
        if self._cells is None:
            raise RuntimeError("%s: this device array has been freed" % where)
        return self._cells

    def to_host(self):
        """A new numpy array with what the device array holds now."""
        return self._usable("to_host").copy()

    def copy_from(self, a):
        """Copy a numpy array of the same shape and dtype into the device array."""
        from . import _interpreter

        _interpreter.copy_into(self._usable("copy_from"), a)

    def free(self):
        """Let the memory go now; the array cannot be used afterwards. A second
        free() does nothing."""
        self._cells = None

    def __repr__(self):
        from . import _interpreter

        return "DeviceArray(shape=%s, dtype=%s, backend='python'%s)" % (
            _interpreter.shape_text(self._shape), _interpreter.dtype_name(self._dtype),
            ", freed" if self._cells is None else "")


strict = None
order = "ascending"
seed = 0
free_running = False
only = None

# What options() accepts, which is every setting above.
_SETTINGS = ("strict", "order", "seed", "free_running", "only")


@contextlib.contextmanager
def options(**settings):
    """Change some of the settings above for the length of a `with` block.

        with hybridizer.python.options(order="descending", only=[(0, 5)]):
            hybridizer.launch(hc, ...)

    What it was is put back on the way out, whether the block raised or not.
    """
    import sys

    module = sys.modules[__name__]
    for name in settings:
        if name not in _SETTINGS:
            raise TypeError("options: unknown setting %r; the settings are %s"
                            % (name, ", ".join(_SETTINGS)))
    before = {name: getattr(module, name) for name in settings}
    try:
        for name, value in settings.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in before.items():
            setattr(module, name, value)
