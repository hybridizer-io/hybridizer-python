# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Check that this machine can run the samples, and say what to fix if not.

    python doctor.py

hybridizer has three GPU backends -- CUDA on an NVIDIA GPU, HIP on an AMD
GPU under Linux or Windows, Metal on a Mac with Apple Silicon -- and one usable is
enough. The fourth, python, runs a kernel in the interpreter on the CPU,
hundreds of times slower; it is not a GPU, and is checked only when
HYBRIDIZER_BACKEND=python asks for it.
The checks run one after another and stop at the first that fails, because
each one needs the one before it. The last transcodes, compiles and runs a
real kernel on the GPU hybridizer picks, so when it passes every sample can
run. Exit code 0 means ready.
"""

import os
import platform
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# The NVIDIA driver CUDA 13.0 needs: the NVRTC hybridizer installs from pip is
# 13.0, and a driver refuses code from a newer compiler than it knows.
MIN_NVIDIA_DRIVER = 580
MIN_CUDA = (13, 0)
# Metal 3.2 and residency sets.
MIN_MACOS = (15, 0)


def ok(what, detail=""):
    print("  [ok]   %-28s %s" % (what, detail))


def info(what, detail=""):
    print("  [--]   %-28s %s" % (what, detail))


def fail(what, detail, fix):
    print("  [FAIL] %-28s %s" % (what, detail))
    print()
    print("  To fix: " + fix.replace("\n", "\n          "))
    sys.exit(1)


def check_python():
    version = "%d.%d.%d" % sys.version_info[:3]
    if sys.version_info < (3, 9):
        fail("Python", version, "use Python 3.9 or newer.")
    if platform.architecture()[0] != "64bit":
        fail("Python", version + ", 32-bit", "use a 64-bit Python.")
    system = platform.system()
    if system not in ("Windows", "Linux", "Darwin"):
        fail("Python", "%s on %s" % (version, system),
             "hybridizer runs on Linux, Windows and macOS.")
    if system == "Darwin":
        if platform.machine() != "arm64":
            fail("Mac", "Intel (%s)" % platform.machine(),
                 "the Metal backend needs Apple Silicon (M1 or later); an Intel "
                 "Mac has no backend.")
        release = platform.mac_ver()[0]
        parts = tuple(int(x) for x in release.split(".")[:2] if x.isdigit())
        if parts and parts < MIN_MACOS:
            fail("macOS", release, "update macOS to %d or later: the Metal backend needs "
                 "Metal 3.2." % MIN_MACOS[0])
    ok("Python", "%s, %s %s" % (version, system, platform.machine()))


def check_numpy():
    try:
        import numpy
    except ImportError:
        fail("numpy", "not installed", "pip install -r requirements.txt")
    ok("numpy", numpy.__version__)


def check_import():
    # In a checkout of the repository, its in-place build counts too, as it
    # does for common.py -- appended, so an installed package still wins.
    source_tree = os.path.join(os.path.dirname(HERE), "src")
    if os.path.isfile(os.path.join(source_tree, "hybridizer", "__init__.py")):
        sys.path.append(source_tree)
    try:
        import hybridizer
    except ImportError as exc:
        if getattr(exc, "name", None) == "hybridizer":
            fail("hybridizer", "not installed", "pip install -r requirements.txt")
        fail("hybridizer", "installed, but would not load",
             "read the message below; it says which library is missing.\n\n"
             + str(exc))
    if not all(hasattr(hybridizer, name) for name in ("parallel", "prange")):
        fail("hybridizer", "these samples need both @parallel and prange",
             "install the package matching these samples. From a development checkout "
             "run python -m pip install . in the repository root.")
    ok("hybridizer", os.path.dirname(hybridizer.__file__))
    return hybridizer


# Said after what to install: what runs without a GPU at all.
PYTHON_BACKEND = ("\n\nWithout a GPU, HYBRIDIZER_BACKEND=python runs the samples on the CPU, in "
                  "the\ninterpreter -- correct, and hundreds of times slower.")


def python_backend_asked():
    return os.environ.get("HYBRIDIZER_BACKEND") == "python"


def no_backend_fix():
    return gpu_fix() + PYTHON_BACKEND


def gpu_fix():
    system = platform.system()
    if system == "Darwin":
        return ("Metal should be there on an Apple Silicon Mac with macOS 15: "
                "the line above says why it is not.")
    nvidia = ("For an NVIDIA GPU: install the NVIDIA driver, R%d or newer\n"
              "(https://www.nvidia.com/Download/index.aspx, or `sudo ubuntu-drivers "
              "install`).\nIn WSL2, install it on Windows, not inside Linux. In a "
              "container, run it\nwith the GPU exposed: docker run --gpus all."
              % MIN_NVIDIA_DRIVER)
    if system == "Windows":
        return (nvidia + "\n\nFor an AMD GPU, install the AMD display driver and HIPRTC "
                "from AMD's rocm-sdk-core wheel or the HIP SDK.\n"
                "https://docs.hybridizer.io/python/getting-started#amd-on-windows")
    return (nvidia + "\n\nFor an AMD GPU: install ROCm 7 (https://rocm.docs.amd.com), "
            "and add your user\nto the video and render groups. In a container: "
            "docker run --device /dev/kfd --device /dev/dri.")


def check_backends(hybridizer):
    usable, unusable = [], []
    for name, can, detail in hybridizer.backends():
        if name == "python":
            # Not a GPU: the interpreter, which every machine has.
            info("backend python", "on the CPU, hundreds of times slower; "
                 "HYBRIDIZER_BACKEND=python to use it")
            continue
        if can:
            ok("backend " + name, detail)
            usable.append((name, detail))
        else:
            # The first line says why; what follows lists every path tried.
            first = detail.splitlines()[0] if detail else ""
            info("backend " + name, re.sub(r"\s*Tried:\s*$", "", first))
            unusable.append((name, detail))
    if not usable and python_backend_asked():
        info("GPU", "none usable; HYBRIDIZER_BACKEND=python, so the samples run on the CPU")
        return
    if not usable:
        print()
        for name, detail in unusable:
            print("  %s: %s" % (name, detail.replace("\n", "\n    ")))
        print()
        fail("GPU", "no backend can run on this machine", no_backend_fix())
    # The CUDA driver can be there and still too old for the NVRTC in use.
    for name, detail in usable:
        found = re.search(r"driver for CUDA (\d+)\.(\d+)", detail)
        if name == "cuda" and found and (int(found.group(1)), int(found.group(2))) < MIN_CUDA:
            fail("NVIDIA driver", detail,
                 "update the NVIDIA driver to R%d or newer: it supports CUDA %d.%d, "
                 "which hybridizer's NVRTC needs." % (MIN_NVIDIA_DRIVER, MIN_CUDA[0], MIN_CUDA[1]))


def check_devices(hybridizer):
    listed = [d for d in hybridizer.devices() if d[0] != "python"]
    for backend, index, name, memory, arch, _ in listed:
        ok("GPU %s:%d" % (backend, index), "%s, %.1f GB%s" % (
            name, memory / 2.0 ** 30, ", " + arch if arch else ""))
    if not listed and not python_backend_asked():
        fail("GPU", "the usable backends see no GPU",
             "check that this machine (or VM, or container) has a GPU attached and "
             "visible to this process.")


def doctor_kernel(n: int, out):
    i = threadIdx.x + blockIdx.x * blockDim.x  # noqa: F821 -- see check_kernel
    if i < n:
        out[i] = 2.0 * i


def check_kernel(hybridizer):
    import numpy

    # A kernel sees the names of the module it is written in, not the locals
    # of whatever function defined or compiled it -- an import inside this
    # function would be invisible to doctor_kernel. The intrinsics cannot be
    # imported at the top of this file either, since they come with hybridizer
    # and the checks above must run without it. So their names are put in this
    # module's globals now, which is where a kernel looks.
    for name in ("threadIdx", "blockIdx", "blockDim"):
        globals()[name] = getattr(hybridizer, name)

    try:
        # No init(): the first call that needs a GPU picks one, as a program would.
        hc = hybridizer.compile(hybridizer.processfunction(doctor_kernel))
        n = 1000
        out = numpy.zeros(n)
        hybridizer.launch(hc, 4, 1, 1, 256, 1, 1, 0, 0, n, out)
    except Exception as exc:  # noqa: BLE001 -- reported, with its message
        fail("kernel", "%s: %s" % (type(exc).__name__, str(exc).splitlines()[0]),
             "this is the message of the step that failed. Under CUDA, \"unsupported "
             "toolchain\" or error 222\nmeans a driver older than the NVRTC in use: "
             "update the driver.")
    if not numpy.array_equal(out, 2.0 * numpy.arange(n)):
        fail("kernel", "ran, but computed the wrong values",
             "please report this, with the output of this script.")
    active = [d for d in hybridizer.devices() if d[5]]
    where = "%s:%d, %s" % active[0][:3] if active else hc["target"]
    ok("kernel", "transcoded, compiled, ran on %s, result checked" % where)
    # Under CUDA, a GPU newer than NVRTC knows is compiled for the newest
    # architecture NVRTC does know. Not a failure: the kernel ran.
    match = re.search(r"^\.target\s+(\S+)", hc.get("ptx", ""), re.MULTILINE)
    if match and active and active[0][4] and match.group(1) != active[0][4]:
        print("         note: the GPU is %s; NVRTC compiled for %s, the closest "
              "architecture it supports." % (active[0][4], match.group(1)))


def main():
    print("Checking this machine for the hybridizer samples:\n")
    check_python()
    check_numpy()
    hybridizer = check_import()
    check_backends(hybridizer)
    check_devices(hybridizer)
    check_kernel(hybridizer)
    print("\nReady. Run every sample with:  python run_all.py")


if __name__ == "__main__":
    main()
