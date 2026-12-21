# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Run ordinary Python functions on a GPU.

    import hybridizer
    @hybridizer.parallel
    def double(n: int, x, out):
        for i in range(n):
            out[i] = 2.0 * x[i]

    double(len(x), x, out)

Use an explicit kernel for operations that need block-wide cooperation.

The intrinsics a kernel is written against -- threadIdx, syncthreads, shared,
atomic_add... -- are importable from here (they live in
hybridizer.intrinsics). What only one backend has is in a module named after
it: hybridizer.cuda, and hybridizer.python for the backend that runs kernels
in this interpreter.

This used to be the extension module itself. It is a package now for one
reason: the CUDA libraries have to be findable before the binary asks for
them, and only Python code running first can arrange that.

The binary does not link against CUDA. It loads the driver and NVRTC the first
time they are needed -- initcuda, cudajitcode -- so `import hybridizer` and
processfunction work on any machine, a Mac included, and the absence of CUDA
is reported by the call that needed it.

Python 3.8 stopped searching PATH for an extension module's dependencies, so
a %PATH% containing the CUDA toolkit no longer helps -- the loader wants
os.add_dll_directory. Without it, `import hybridizer` failed with "DLL load
failed while importing hybridizer" and nothing said which DLL. It is nvrtc,
which CUDA 13 puts in %CUDA_PATH%\\bin\\x64 and earlier toolkits in
%CUDA_PATH%\\bin. There is nowhere to put that call except ahead of the import,
and nowhere ahead of the import except here.

On Linux the loader's own search applies, then CUDA_PATH, CUDA_HOME and
/usr/local/cuda (native/backends/cuda/CudaApi.cpp).

On Windows the AMD display driver provides the HIP runtime. The optional
hiprtc compiler comes from HIP_PATH, ROCM_PATH or AMD's rocm-sdk-core wheel.

A wheel from PyPI is built on a machine whose toolkit the user does not have,
so it depends on the pip package nvidia-cuda-nvrtc instead, and NVRTC is looked
for there first: site-packages/nvidia/cu<major>, bin\\x86_64 on Windows and lib
on Linux. With it, the NVIDIA driver is the only thing a user installs by hand.
"""

import os
import sys


def _pip_nvrtc_directory(series):
    """Where nvidia-cuda-nvrtc put NVRTC, and for which CUDA major.

    `nvidia` is a namespace package that several NVIDIA wheels share, so it is
    asked for its search locations rather than imported for a __file__ it does
    not have. The major is the one the package depends on (NVRTC_SERIES, from
    setup.py); without it, the newest major installed.

    Returns (directory, major), or (None, None).
    """
    majors = [series[0]] if series else [13, 12]
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        return None, None
    if spec is None or not spec.submodule_search_locations:
        return None, None
    sub = os.path.join("bin", "x86_64") if sys.platform == "win32" else "lib"
    for major in majors:
        for location in spec.submodule_search_locations:
            directory = os.path.join(location, "cu%d" % major, sub)
            if os.path.isdir(directory):
                return directory, major
    return None, None


def _preload_pip_nvrtc(directory, major):
    """Load the pip NVRTC on Linux, so the extension's dlopen of
    libnvrtc.so.<major> resolves to it.

    The loader matches a needed library against the sonames already loaded
    before it searches any path, which is what makes this enough. Nothing
    happens when the file is not there: the rpath and LD_LIBRARY_PATH still get
    their turn, as they did before the wheel existed.
    """
    if directory is None or sys.platform == "win32":
        return
    path = os.path.join(directory, "libnvrtc.so.%d" % major)
    if os.path.isfile(path):
        import ctypes
        # NVRTC opens its builtins library by bare name at the first compile,
        # and has no RUNPATH to look beside itself, so from a pip install every
        # compile failed with "failed to open libnvrtc-builtins.so.13.0". A
        # library already loaded is found by its soname, so loading it first,
        # by path, is enough.
        for name in sorted(os.listdir(directory)):
            if name.startswith("libnvrtc-builtins.so"):
                ctypes.CDLL(os.path.join(directory, name), mode=ctypes.RTLD_GLOBAL)
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def _add_cuda_dll_directories(pip_directory=None):
    """Tell the Windows loader where the CUDA DLLs are.

    The extension loads them with LoadLibraryEx(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS),
    which searches the directories added here: nvidia-cuda-nvrtc's first -- the
    version the package was pinned to, where a toolkit on the machine may be any
    version at all -- then CUDA_PATH's (or CUDA_HOME's) bin directories.
    """
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    if pip_directory is not None:
        os.add_dll_directory(pip_directory)
    root = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if not root:
        return
    for sub in (os.path.join("bin", "x64"), "bin"):
        directory = os.path.join(root, sub)
        if os.path.isdir(directory):
            os.add_dll_directory(directory)


def _add_hip_dll_directory():
    """Make hiprtc and its dependencies visible together on Windows."""
    if sys.platform != "win32":
        return
    import glob
    import importlib.util

    roots = [os.environ.get("HIP_PATH"), os.environ.get("ROCM_PATH")]
    try:
        spec = importlib.util.find_spec("_rocm_sdk_core")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        roots.extend(spec.submodule_search_locations)
    for root in roots:
        if root and os.path.isabs(root):
            directory = os.path.join(root, "bin")
            if glob.glob(os.path.join(glob.escape(directory), "hiprtc[0-9]*.dll")):
                # Add one directory only. Windows does not specify the
                # search order between multiple AddDllDirectory calls.
                return os.add_dll_directory(directory)


# Written by setup.py at build time: the NVRTC series the package depends on,
# which says which of nvidia-cuda-nvrtc's directories is the one to use.
try:
    from ._build_info import NVRTC_SERIES as _NVRTC_SERIES
except ImportError:                                           # pragma: no cover
    _NVRTC_SERIES = None

_PIP_NVRTC_DIRECTORY, _PIP_NVRTC_MAJOR = _pip_nvrtc_directory(_NVRTC_SERIES)
_preload_pip_nvrtc(_PIP_NVRTC_DIRECTORY, _PIP_NVRTC_MAJOR)
_add_cuda_dll_directories(_PIP_NVRTC_DIRECTORY)
_HIP_DLL_DIRECTORY = _add_hip_dll_directory()

# The binary links against nothing of CUDA's or HIP's, so this import works on
# any machine; a missing runtime shows at init() and backends().
from . import _hybridizer                                      # noqa: E402

from . import cuda, intrinsics, python                         # noqa: E402

# Re-exported by walking the binary rather than by listing its names, less
# what a backend module takes: those are reached as hybridizer.cuda.<name>.
#
# Directive: do not replace this with a hand-written list of imports. The
# extension's method table is the one place its surface is declared, and a
# second copy here is a second place for it to be out of date -- which is the
# failure this code base has had more of than any other.
__all__ = []
for _name in dir(_hybridizer):
    if _name.startswith("_") or _name in cuda.__all__:
        continue
    globals()[_name] = getattr(_hybridizer, _name)
    __all__.append(_name)
for _name in intrinsics.__all__:
    if not _name.startswith("_"):
        globals()[_name] = getattr(intrinsics, _name)
        __all__.append(_name)
__all__ += ["cuda", "intrinsics", "python"]

# The eight entry points the python backend (hybridizer.python) has to see
# before the extension does, in place of the extension's own: each calls
# through to it, arguments untouched, unless that backend is in use. Wrapped,
# not listed: the names they replace came from the walk above.
from ._dispatch import (backends, compile, device_array, device_empty,   # noqa: E402
                        devices, init, launch, processfunction)
from ._parallel import parallel, prange                                 # noqa: E402
__all__ += ["parallel", "prange"]
__all__.sort()

del _name
