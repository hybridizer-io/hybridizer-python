# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The entry points the python backend has to see before the extension does.

The extension knows CUDA, HIP and Metal; the python backend lives on this
side (hybridizer/_interpreter.py). These seven names are the extension's own,
wrapped: while the python backend is not the one in use, each calls through
to the extension with its arguments untouched, and answers or raises what it
does. Every other name of the extension is re-exported as it is, by the walk
in __init__.py.

    init             init("python"), or init() with HYBRIDIZER_BACKEND=python,
                     chooses the python backend; it is never chosen otherwise.
                     When no GPU can be used, the refusal says it exists.
    backends         the extension's list, and the python backend, usable.
    devices          the extension's list, and the interpreter, its one device.
    processfunction  transcodes for CUDA by default under the python backend.
    compile, launch  the python backend's own while it is in use; under a GPU
                     backend, a kernel only the python backend can run is
                     refused by name, and so is a device array it made.
    device_array,    the python backend's own while it is in use: the host's
    device_empty     memory, in a hybridizer.python.DeviceArray.

hybridizer.DeviceArray, the extension's type, is not wrapped: its methods
belong to the backend that made the array, and only launch hands one to
another backend, which the python backend's launch refuses.

Which backend is in use: the last init()'s choice; before any init(), the
python backend if HYBRIDIZER_BACKEND says python, else whatever the extension
picks, as it always has.
"""

import functools
import os
import platform
import sys

from . import _hybridizer as _native
from . import _interpreter
from . import python as _settings

# The backend and requested device once init() has chosen; None before.
_chosen = None
# Whether the python backend has been initialised, by init() or by the first
# entry point that ran under it: what devices() marks as in use.
_python_initialised = False

_HINT = ("\n  python: hybridizer.init(\"python\") runs kernels on this machine's CPU instead, "
         "in the interpreter, one GPU thread at a time -- hundreds of times slower than a GPU, "
         "so it is never chosen for you")


def backend_key():
    """Cache key for @parallel, without enumerating devices on each call."""
    if _chosen is not None:
        return _chosen
    return os.environ.get("HYBRIDIZER_BACKEND"), os.environ.get("HYBRIDIZER_DEVICE")


def python_in_use():
    """Whether the entry points are the python backend's."""
    return backend_key()[0] == "python"


def _device_index(device, where):
    """The python backend's device: 0, its only one, or a refusal worded as
    the extension words one (Module.cpp, InitBackend)."""
    if device is None:
        named = os.environ.get("HYBRIDIZER_DEVICE")
        if not named:
            return 0
        try:
            device = int(named.strip(), 10)
        except ValueError:
            device = -1
        if device < 0 or device > 1 << 20:
            raise ValueError("HYBRIDIZER_DEVICE must be a device index, such as 0, not '%s'" % named)
    elif not isinstance(device, int) or device < 0 or device > 1 << 20:
        raise ValueError("%s: device must be a device index, such as 0, not %r" % (where, device))
    if device != 0:
        raise RuntimeError("%s: no backend could be initialised:\n  python: there is no device %d, "
                           "this backend sees 1 device" % (where, device))
    return 0


def _initialise_python(where):
    """The python backend initialised by the first entry point that needs it,
    as the extension initialises a GPU backend: HYBRIDIZER_DEVICE is checked
    then, and not again once it has passed."""
    global _python_initialised
    if not _python_initialised:
        _device_index(None, where)
        _python_initialised = True


def _from_the_extension(call, *args, **kwargs):
    """A call into the extension, its refusals of a backend completed with
    the python backend: in the list of the backends this build knows, and as
    what to do when no GPU can be used."""
    try:
        return call(*args, **kwargs)
    except ValueError as exc:
        text = str(exc)
        if "unknown backend" in text and "this build knows: " in text:
            raise ValueError(text + ", python") from None
        raise
    except RuntimeError as exc:
        text = str(exc)
        if "no backend could be initialised" in text:
            raise RuntimeError(text + _HINT) from None
        raise


def _refuse_python_only(kernel, where):
    if isinstance(kernel, dict) and kernel.get("target") == "python":
        raise ValueError("%s: kernel '%s' can only run on the python backend: the transcoder refused "
                         "it, and it was kept because hybridizer.python.strict is off. The "
                         "transcoder said: %s" % (where, kernel.get("kernelname"),
                                                  kernel.get("refused", "?")))


def _wraps(native, extra):
    def decorate(function):
        function = functools.wraps(native)(function)
        function.__doc__ = (native.__doc__ or "") + "\n\n" + extra
        return function
    return decorate


@_wraps(_native.init, 'init("python"), or HYBRIDIZER_BACKEND=python, chooses the python '
                      'backend (hybridizer.python), which is never chosen otherwise.')
def init(*args, **kwargs):
    global _chosen, _python_initialised

    def requested(backend=None, device=None):
        return backend, device

    backend, device = requested(*args, **kwargs)
    if backend is None or backend == "":
        if os.environ.get("HYBRIDIZER_BACKEND") == "python":
            backend = "python"
    if backend == "python":
        _device_index(device, "init")
        _python_initialised = True
        _chosen = ("python", 0)
        return "python"
    name = _from_the_extension(_native.init, *args, **kwargs)
    _chosen = (name, device if device is not None else os.environ.get("HYBRIDIZER_DEVICE"))
    return name


@_wraps(_native.backends, "The python backend is listed last, usable everywhere.")
def backends():
    listed = _native.backends()
    listed.append(("python", True, "%s %s, on the CPU: runs a kernel in the interpreter, one GPU "
                   "thread at a time, hundreds of times slower than a GPU; never chosen for you -- "
                   "init(\"python\") or HYBRIDIZER_BACKEND=python"
                   % (platform.python_implementation(), platform.python_version())))
    return listed


def _host_memory():
    """The machine's memory, in bytes, which is the python backend's; 0 where
    it cannot be read."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        pass
    if sys.platform == "win32":
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("pagetotal", ctypes.c_ulonglong), ("pageavailable", ctypes.c_ulonglong),
                        ("virtualtotal", ctypes.c_ulonglong), ("virtualavailable", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong)]
        status = _Status()
        status.length = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.total)
    return 0


@_wraps(_native.devices, "The python backend's one device, the interpreter, is listed last.")
def devices():
    listed = _native.devices()
    python = python_in_use() and _python_initialised
    if python:
        listed = [row[:5] + (False,) for row in listed]
    listed.append(("python", 0, "%s %s, the interpreter" % (platform.python_implementation(),
                                                             platform.python_version()),
                   _host_memory(), platform.machine(), python))
    return listed


@_wraps(_native.processfunction, "Under the python backend the target is CUDA unless named, "
                                 "and hybridizer.python.strict says what a refusal does.")
def processfunction(*args, **kwargs):
    if not python_in_use():
        return _native.processfunction(*args, **kwargs)
    # As the extension does: a backend chosen if it can be, and nothing said
    # if it cannot -- transcoding needs none, and compile will say why.
    try:
        _initialise_python("processfunction")
    except (RuntimeError, ValueError):
        pass
    return _interpreter.processfunction(*args, **kwargs)


@_wraps(_native.compile, "Under the python backend there is nothing to compile: the same dict is "
                         "answered, with boundscheck recorded.")
def compile(*args, **kwargs):
    if python_in_use():
        _initialise_python("compile")
        return _interpreter.compile(*args, **kwargs)
    _refuse_python_only(args[0] if args else kwargs.get("kernel"), "compile")
    return _from_the_extension(_native.compile, *args, **kwargs)


@_wraps(_native.launch, "Under the python backend the kernel runs in the interpreter; "
                        "see hybridizer.python.")
def launch(*args, **kwargs):
    if python_in_use():
        _initialise_python("launch")
        return _interpreter.launch(args, kwargs)
    _refuse_python_only(args[0] if args else None, "launch")
    try:
        return _from_the_extension(_native.launch, *args, **kwargs)
    except RuntimeError as exc:
        # The extension refuses the python backend's device array as an
        # object it cannot marshal; said here, after the fact, so that a
        # launch that is not refused pays nothing for it.
        if ("no backend could be initialised" in str(exc)
                or not any(_holds_python_device_array(value) for value in args[1:])):
            raise
        in_use = [row[0] for row in _native.devices() if row[5]]
        raise RuntimeError("launch (marshalling): A device array argument was allocated under python, "
                           "and the backend in use is %s: a device array is only usable under the "
                           "backend it was allocated in" % (in_use[0] if in_use else "a GPU's")) from None


def _holds_python_device_array(value):
    if isinstance(value, _settings.DeviceArray):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_python_device_array(item) for item in value)
    return False


@_wraps(_native.device_array, "Under the python backend the device is the host: the array is a "
                              "hybridizer.python.DeviceArray, with the same attributes and methods.")
def device_array(*args, **kwargs):
    if python_in_use():
        _initialise_python("device_array")
        return _interpreter.device_array(*args, **kwargs)
    return _from_the_extension(_native.device_array, *args, **kwargs)


@_wraps(_native.device_empty, "Under the python backend the device is the host: the array is a "
                              "hybridizer.python.DeviceArray, with the same attributes and methods.")
def device_empty(*args, **kwargs):
    if python_in_use():
        _initialise_python("device_empty")
        return _interpreter.device_empty(*args, **kwargs)
    return _from_the_extension(_native.device_empty, *args, **kwargs)
