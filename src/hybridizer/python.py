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
kernel runs with Python's semantics, the device with the transcoder's:
integers are unbounded here and 64 bits there, a division by zero or an index
outside its array raises here and does something else there, a float32 cell
may round differently, an exception ends a thread here where a device thread
carries on from the caller. A kernel that runs here can still fail to compile
for a GPU, or give another answer there.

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
                  the interpreter switches between them every 10 microseconds
                  for the length of the launch, to shake out races. Blocks
                  still run one after the other.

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
"""

import contextlib

__all__ = ["TranscodeWarning", "free_running", "only", "options", "order",
           "seed", "strict"]


class TranscodeWarning(UserWarning):
    """A kernel the transcoder refused, kept for the python backend because
    hybridizer.python.strict is off. The message is the transcoder's."""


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
