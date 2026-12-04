# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#
# Build script for the hybridcuda extension module.
#
# Was MSVC-only: the compile and link flags were hardcoded Visual Studio
# switches (/ZI /Od /EHa, /DEBUG /LTCG:OFF) and the library path assumed
# $CUDA_PATH/lib/x64. Flags are now selected per toolchain, and distutils has
# been replaced by setuptools (distutils was removed from the stdlib in 3.12).
#
# Constraint: NVRTC and the CUDA driver API are required to build; there is no
# CPU fallback in this extension. On a host without a CUDA toolkit you can
# still exercise the front half of the pipeline with tests/run.sh, which builds
# only hybast.cpp and needs nothing but Python headers.

import glob
import os
import re
import shutil
import sys

from setuptools import Extension, setup

IS_WINDOWS = sys.platform == "win32"


def cuda_paths():
    root = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if not root:
        for candidate in ("/usr/local/cuda", "/opt/cuda"):
            if os.path.isdir(candidate):
                root = candidate
                break
    if not root:
        raise SystemExit(
            "set CUDA_PATH (or CUDA_HOME) to a CUDA toolkit; hybridcuda links "
            "against the CUDA driver API and NVRTC"
        )

    include = os.path.join(root, "include")
    if IS_WINDOWS:
        libdirs = [os.path.join(root, "lib", "x64")]
    else:
        # lib64 on most distributions, lib on others; keep both.
        libdirs = [
            d
            for d in (os.path.join(root, "lib64"), os.path.join(root, "lib"))
            if os.path.isdir(d)
        ]
        # A build machine without a GPU driver -- the manylinux container the
        # wheels are built in -- has no libcuda.so; the toolkit ships a stub
        # to link against instead. Linked only: it is not added to the rpath,
        # because at run time the real one comes from the driver.
        libdirs += [os.path.join(d, "stubs") for d in libdirs
                    if os.path.isfile(os.path.join(d, "stubs", "libcuda.so"))]
    return root, include, libdirs


CUDA_ROOT, CUDA_INCLUDE, CUDA_LIBDIRS = cuda_paths()


def cuda_version():
    """The CUDA_VERSION the extension will compile against, or None.

    Read from the toolkit's own cuda.h, which is the same number the C++ sees
    -- hybridcuda_initcuda switches on it, because CUDA 13 gave cuCtxCreate a
    fourth parameter.
    """
    try:
        with open(os.path.join(CUDA_INCLUDE, "cuda.h"), "r",
                  encoding="utf-8", errors="replace") as header:
            for line in header:
                match = re.match(r"#define\s+CUDA_VERSION\s+(\d+)", line)
                if match:
                    return int(match.group(1))
    except OSError:
        pass
    return None


def nvrtc_dll():
    """The name of the nvrtc DLL in this toolkit, or None off Windows.

    Found rather than derived. NVIDIA's soname follows no rule anyone here can
    rely on -- CUDA 11.0 shipped nvrtc64_110_0.dll, 11.2 onwards
    nvrtc64_112_0.dll, 12.x nvrtc64_120_0.dll, 13.x nvrtc64_130_0.dll -- so a
    name computed from the version number is a rule waiting to be wrong about a
    release nobody here has seen. The file that is there is the file the binary
    will ask for, because it is the toolkit being linked against.
    """
    if not IS_WINDOWS:
        return None
    # Matched by shape rather than by excluding suffixes. CUDA 13.0's bin\x64
    # holds nvrtc64_130_0.dll, nvrtc64_130_0.alt.dll and
    # nvrtc-builtins64_130.dll; the alternate build is spelled with a dot, a
    # filter on "_alt.dll" missed it, and sorted() puts ".alt.dll" first -- so
    # this recorded nvrtc64_130_0.alt.dll, which is not what the binary
    # imports. dumpbin /dependents on the built .pyd says nvrtc64_130_0.dll.
    #
    # One pattern excludes the alternate build in either spelling and the
    # builtins library at the same time, where a list of things to reject
    # would need extending for each new way of naming one.
    shape = re.compile(r"nvrtc64_\d+_\d+\.dll\Z")
    for sub in (os.path.join("bin", "x64"), "bin"):
        found = sorted(os.path.basename(f)
                       for f in glob.glob(os.path.join(CUDA_ROOT, sub, "nvrtc64_*.dll"))
                       if shape.match(os.path.basename(f)))
        if found:
            # More than one real match has never been seen. The first wins,
            # which is a guess, and it is the only one left here.
            return found[0]
    return None


def write_build_info():
    """Tell the package what this build links against.

    It exists for one message: the one a user sees when the extension will not
    load. Without it that message can only say "a directory containing
    bin\\x64\\nvrtc64_*.dll", which a CUDA 12 toolkit satisfies while the
    binary wants CUDA 13's nvrtc -- so the hint was technically true and
    actively misleading, in what is the likeliest way for this to go wrong.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "hybridcuda", "_build_info.py")
    with open(path, "w", encoding="utf-8") as out:
        out.write(
            "# Generated by setup.py. Not committed: it describes one build on\n"
            "# one machine, so a copy in the repository would describe somebody\n"
            "# else's.\n"
            "CUDA_VERSION = %r\n"
            "NVRTC_DLL = %r\n" % (cuda_version(), nvrtc_dll()))


write_build_info()

def nvrtc_requirement():
    """The pip package that provides NVRTC at run time, pinned to this build.

    nvidia-cuda-nvrtc puts the same library the toolkit has under
    site-packages/nvidia/cu<major>, and hybridcuda/__init__ looks there first,
    so an installed wheel needs the NVIDIA driver and nothing else.

    Pinned to the minor version built against rather than to the major: NVRTC
    writes PTX at its own ISA version, and the driver refuses PTX newer than it
    understands -- the "unsupported toolchain" error. A floating 13.x would
    raise the driver a user needs with every NVIDIA release; 13.0.* keeps it at
    what CUDA 13.0 asks for.
    """
    version = cuda_version()
    if version is None:
        return []
    major, minor = version // 1000, (version % 1000) // 10
    # Only where NVIDIA publishes the wheel; elsewhere a toolkit is the way.
    marker = ("platform_system == 'Windows' or (platform_system == 'Linux' and "
              "(platform_machine == 'x86_64' or platform_machine == 'aarch64'))")
    return ["nvidia-cuda-nvrtc==%d.%d.*; %s" % (major, minor, marker)]


def package_version():
    """HYBRIDCUDA_VERSION when the release workflow sets it, from the tag.

    A tag v0.3.0 publishes version 0.3.0.
    """
    return os.environ.get("HYBRIDCUDA_VERSION", "0.2.dev0")


def long_description():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PYPI.md")
    try:
        with open(path, "r", encoding="utf-8") as text:
            return text.read()
    except OSError:
        return ""


if IS_WINDOWS:
    extra_compile_args = ["/EHsc"]
    extra_link_args = []
else:
    extra_compile_args = ["-std=c++14", "-fexceptions"]
    extra_link_args = ["-Wl,-rpath," + d for d in CUDA_LIBDIRS
                       if os.path.basename(d) != "stubs"]

hybridcuda = Extension(
    "hybridcuda._hybridcuda",
    language="c++",
    define_macros=[("PYTHONCAPI_EXPORTS", None), ("NDEBUG", None)],
    include_dirs=[".", CUDA_INCLUDE],
    library_dirs=CUDA_LIBDIRS,
    libraries=["cuda", "nvrtc"],
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
    sources=[
        "dllmain.cpp",  # empty translation unit off Windows
        "CUDAPython.cpp",
        "PythonCAPI.cpp",
        "hybast.cpp",  # arena + JSON -> AST reader
        "Transcoder/Hybridizer.cpp",
        "Transcoder/HybType.cpp",
        "Transcoder/CUDAKernel.cpp",
        "Transcoder/CUDAKernelWriter.cpp",
        "Transcoder/HybridPythonWriter.cpp",
        "Transcoder/TargetDialect.cpp",
        "Backends/Cuda/CudaBackend.cpp",
    ],
)

setup(
    name="hybridcuda",
    version=package_version(),
    description="Transcodes Python functions to CUDA kernels and JITs them",
    long_description=long_description(),
    long_description_content_type="text/markdown",
    author="Hybridizer",
    license="MIT",
    url="https://github.com/hybridizer-io/hybridizer-python-gpu",
    project_urls={
        "Samples": "https://github.com/hybridizer-io/hybridizer-python-gpu/tree/main/samples",
        "Documentation": "https://docs.hybridizer.io/",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
        # Not ":: 13": PyPI rejects an upload naming a classifier it does
        # not list, and the bare one is listed whatever the version.
        "Environment :: GPU :: NVIDIA CUDA",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Topic :: Software Development :: Compilers",
        "Topic :: Scientific/Engineering",
    ],
    install_requires=nvrtc_requirement(),
    ext_modules=[hybridcuda],
    # The binary lives in the hybridcuda package rather than being the module
    # itself, so that __init__ can point the Windows loader at the CUDA DLLs
    # before it is loaded.
    packages=["hybridcuda"],
    # The runtime headers the extension compiles every kernel against at run
    # time; CUDAPython.cpp looks for them in hybridcuda/include.
    package_data={"hybridcuda": ["include/*.cuh", "include/*.h"]},
    # hybridcuda_ast: imported by the extension at transcode time to parse
    # source into the JSON the C++ reader consumes. Top level and not inside
    # the package on purpose -- see its own header.
    # hybcuda: the CUDA surface a kernel is written against, thread indices and
    # barriers. A separate import; it is what the kernel's source names.
    py_modules=["hybridcuda_ast", "hybcuda"],
    python_requires=">=3.8",
)
