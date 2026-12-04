# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Run ordinary Python functions on a GPU.

    import hybridizer
    from hybridizer import threadIdx

    hybridizer.init()                              # the first usable backend
    hc = hybridizer.compile(hybridizer.processfunction(kernel))
    hybridizer.launch(hc, 1, 1, 1, 256, 1, 1, 0, 0, out)

The intrinsics a kernel is written against -- threadIdx, syncthreads, shared,
atomic_add... -- are importable from here (they live in
hybridizer.intrinsics). What only one backend has is in a module named after
it: hybridizer.cuda.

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
/usr/local/cuda (Backends/Cuda/CudaApi.cpp).

A wheel from PyPI is built on a machine whose toolkit the user does not have,
so it depends on the pip package nvidia-cuda-nvrtc instead, and NVRTC is looked
for there first: site-packages/nvidia/cu<major>, bin\\x86_64 on Windows and lib
on Linux. With it, the NVIDIA driver is the only thing a user installs by hand.
"""

import glob
import os
import sys


def _pip_nvrtc_directory(cuda_version):
    """Where nvidia-cuda-nvrtc put NVRTC, and for which CUDA major.

    `nvidia` is a namespace package that several NVIDIA wheels share, so it is
    asked for its search locations rather than imported for a __file__ it does
    not have. The major comes from the build when it had a toolkit: that is
    the NVRTC the package depends on. A build without one takes the newest
    major installed.

    Returns (directory, major), or (None, None).
    """
    majors = [cuda_version // 1000] if cuda_version else [13, 12]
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

    Returns (variable, root, directories added). The first two come back as
    well as the directories because the caller has outcomes to tell apart --
    no variable set, a variable pointing somewhere with no bin directory, and
    directories actually added -- and because a message that says "CUDA_PATH
    is ..." about a root that came from CUDA_HOME names the wrong variable.

    CUDA_PATH is what the toolkit's installer sets and what setup.py reads;
    CUDA_HOME is accepted for the same reason setup.py accepts it.

    `pip_directory` is nvidia-cuda-nvrtc's, added ahead of the toolkit's: it is
    the version the wheel was pinned to, where a toolkit on the machine may be
    any version at all.
    """
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return None, None, []
    added = []
    if pip_directory is not None:
        os.add_dll_directory(pip_directory)
        added.append(pip_directory)
    for variable in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(variable)
        if root:
            break
    else:
        return None, None, added
    for sub in (os.path.join("bin", "x64"), "bin"):
        directory = os.path.join(root, sub)
        if os.path.isdir(directory):
            os.add_dll_directory(directory)
            added.append(directory)
    return variable, root, added


def _binary(where):
    """The extension's path, as absolutely as can be said before it loads.

    The binary is what failed, so its name cannot be asked of it. `where` is
    the package directory, which makes the answer absolute -- the previous
    version printed "hybridizer\\_hybridizer*.pyd", relative to a working
    directory nobody knows, in a message telling someone to run a command on
    it.
    """
    if where is None:
        return "the hybridizer extension"
    for name in sorted(glob.glob(os.path.join(where, "_hybridizer*"))):
        if not name.endswith(".py"):
            return name
    return os.path.join(where, "_hybridizer*")


def _import_failure_message(exc, variable, root, added, nvrtc=None, cuda=None,
                            where=None):
    """What to tell someone whose extension would not load.

    Kept separate from the import it explains, and taking its state as
    arguments, so that every outcome can be read back without a Windows machine
    and without a failing import -- which is how the first version of this
    shipped a false statement. It reported "CUDA_PATH is not set" for a
    CUDA_PATH that was set and wrong, the two being indistinguishable once the
    directory list came back empty, and a stale variable left behind by an
    uninstalled toolkit is the likelier of the two in practice.

    `nvrtc` is the DLL this build needs and `cuda` the CUDA_VERSION it was
    compiled against, both recorded by setup.py. They are what makes the last
    case useful: the directories exist, so the question is no longer where to
    look but what is not there. Pointing CUDA_PATH at a CUDA 12 toolkit when
    the binary wants CUDA 13's nvrtc satisfies "a directory containing
    bin\\x64\\nvrtc64_*.dll" exactly, which made the old hint true and
    misleading at once.
    """
    lines = [str(exc), "",
             "hybridizer links against the CUDA driver API (nvcuda.dll, which "
             "the NVIDIA driver installs) and NVRTC (from the pip package "
             "nvidia-cuda-nvrtc, or from a CUDA toolkit)."]
    if root is None and not added:
        lines.append("Neither CUDA_PATH nor CUDA_HOME is set, so nothing was "
                     "added to the DLL search path.")
    elif not added:
        lines.append("%s is %s, which contains neither bin\\x64 nor bin."
                     % (variable, root))
    else:
        lines.append("Searched for their DLLs in: %s." % ", ".join(added))
        if nvrtc is not None:
            built = "" if cuda is None else (" (CUDA %d.%d)" %
                                             (cuda // 1000, (cuda % 1000) // 10))
            if any(os.path.isfile(os.path.join(d, nvrtc)) for d in added):
                # Nothing is necessarily missing here. The loader may have found
                # this file and refused it: a corrupt or wrong-architecture DLL
                # comes back as "not a valid Win32 application". Saying "the
                # missing dependency is something else", as this did, asserted
                # more than this code can know -- so it now says only what it
                # does know and leaves the reason to the line the loader wrote.
                lines.append("%s is there, so it is that file, or something it "
                             "depends on, that would not load -- the loader's "
                             "own reason is the first line above." % nvrtc)
                lines.append("`dumpbin /dependents` from a Visual Studio "
                             "developer prompt, or any PE dependency viewer, "
                             "lists what %s actually imports." % _binary(where))
                # No closing hint: the directory it would name is the one the
                # file was just found in, so the advice is already followed and
                # would send the reader round in a circle.
                return "\n".join(lines)
            else:
                lines.append("None of them contains %s, which this build of "
                             "hybridizer needs%s." % (nvrtc, built))

    wanted = "bin\\x64\\nvrtc64_*.dll" if nvrtc is None else ("bin\\x64\\" + nvrtc)
    if cuda is not None:
        lines.append("Install NVRTC with `pip install \"nvidia-cuda-nvrtc==%d.%d.*\"`, "
                     "or set CUDA_PATH to a toolkit root -- the directory that "
                     "contains %s." % (cuda // 1000, (cuda % 1000) // 10, wanted))
    else:
        lines.append("Set CUDA_PATH to the toolkit root -- the directory that "
                     "contains %s." % wanted)
    return "\n".join(lines)


# Written by setup.py at build time: the CUDA_VERSION the binary compiled
# against and the name of the nvrtc DLL that was in that toolkit. Absent if the
# package was built by an older setup.py, which the message copes with.
#
# Underscored, and staying that way: the only moment either value would help is
# while diagnosing a failed import, and nothing here is reachable then. Once
# the import succeeds there is nothing left to debug about the DLLs, and the
# message below prints both values at the moment they matter.
try:
    from ._build_info import CUDA_VERSION as _CUDA_VERSION
    from ._build_info import NVRTC_DLL as _NVRTC_DLL
except ImportError:                                           # pragma: no cover
    _CUDA_VERSION = None
    _NVRTC_DLL = None

# Read before the DLL directories are set up, because the build's CUDA major
# says which of nvidia-cuda-nvrtc's directories is the one to use.
_PIP_NVRTC_DIRECTORY, _PIP_NVRTC_MAJOR = _pip_nvrtc_directory(_CUDA_VERSION)
_preload_pip_nvrtc(_PIP_NVRTC_DIRECTORY, _PIP_NVRTC_MAJOR)

_CUDA_PATH_VARIABLE, _CUDA_PATH_ROOT, _CUDA_DLL_DIRECTORIES = \
    _add_cuda_dll_directories(_PIP_NVRTC_DIRECTORY)

try:
    from . import _hybridizer
except ImportError as _exc:                                   # pragma: no cover
    # The message the loader gives on Windows names neither the missing DLL nor
    # the reason, so say what was tried. A raise from here is the first thing a
    # user sees when the toolkit is absent or in an unexpected place, and the
    # chained traceback keeps the loader's own text.
    if sys.platform == "win32":
        raise ImportError(_import_failure_message(
            _exc, _CUDA_PATH_VARIABLE, _CUDA_PATH_ROOT, _CUDA_DLL_DIRECTORIES,
            _NVRTC_DLL, _CUDA_VERSION,
            os.path.dirname(os.path.abspath(__file__)))) from _exc
    raise


from . import cuda, intrinsics                                 # noqa: E402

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
__all__ += ["cuda", "intrinsics"]
__all__.sort()

del _name
