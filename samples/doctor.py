"""Check that this machine can run the samples, and say what to fix if not.

    python doctor.py

Runs one check after another and stops at the first that fails, because each
one needs the one before it: no point compiling a kernel without a driver.
The last check transcodes, compiles and runs a real kernel, so when it passes
every sample can run. Exit code 0 means ready.
"""

import os
import platform
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# The driver CUDA 13.0 needs; the hybridcuda wheels are built with CUDA 13.0.
MIN_DRIVER = 580


def ok(what, detail=""):
    print("  [ok]   %-28s %s" % (what, detail))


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
    if system not in ("Windows", "Linux"):
        fail("Python", "%s on %s" % (version, system),
             "hybridcuda runs on Windows and Linux with an NVIDIA GPU; "
             "macOS has no CUDA.")
    ok("Python", "%s, %s %s" % (version, system, platform.machine()))


def check_numpy():
    try:
        import numpy
    except ImportError:
        fail("numpy", "not installed", "pip install -r requirements.txt")
    ok("numpy", numpy.__version__)


def check_gpu():
    smi = shutil.which("nvidia-smi")
    if smi is None:
        fail("NVIDIA driver", "nvidia-smi not found",
             "install the NVIDIA driver for your GPU (R%d or newer):\n"
             "https://www.nvidia.com/Download/index.aspx\n"
             "In WSL2, install the driver on Windows, not inside Linux.\n"
             "In a container, run it with the GPU exposed (docker run --gpus all)."
             % MIN_DRIVER)
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,driver_version,compute_cap",
             "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30,
        ).stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        fail("NVIDIA driver", str(exc), "check that the NVIDIA driver works: run nvidia-smi.")
    first = out.splitlines()[0] if out else ""
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        fail("NVIDIA GPU", first or "no GPU reported",
             "nvidia-smi sees no GPU. Check the driver install, and that this "
             "machine (or VM, or container) has an NVIDIA GPU attached.")
    name, driver, cap = parts[0], parts[1], parts[2]
    major = int(re.match(r"\d+", driver).group(0)) if re.match(r"\d+", driver) else 0
    if major < MIN_DRIVER:
        fail("NVIDIA driver", "%s, driver %s" % (name, driver),
             "update the NVIDIA driver to R%d or newer; CUDA 13.0 needs it."
             % MIN_DRIVER)
    ok("NVIDIA GPU", "%s, driver %s, compute capability %s" % (name, driver, cap))
    return "sm_" + cap.replace(".", "")


def check_import():
    # In a checkout of the repository, its in-place build counts too, as it
    # does for common.py -- appended, so an installed package still wins.
    source_tree = os.path.dirname(HERE)
    if os.path.isfile(os.path.join(source_tree, "hybridcuda", "__init__.py")):
        sys.path.append(source_tree)
    try:
        import hybridcuda
    except ImportError as exc:
        if getattr(exc, "name", None) == "hybridcuda":
            fail("hybridcuda", "not installed", "pip install -r requirements.txt")
        fail("hybridcuda", "installed, but would not load",
             "read the message below; it says which library is missing.\n\n"
             + str(exc))
    where = os.path.dirname(hybridcuda.__file__)
    nvrtc = getattr(hybridcuda, "_PIP_NVRTC_DIRECTORY", None)
    ok("hybridcuda", "%s (NVRTC from %s)" % (
        where, "the nvidia-cuda-nvrtc package" if nvrtc else "a CUDA toolkit"))
    return hybridcuda


def check_context(hybridcuda):
    status = hybridcuda.initcuda()
    if status != 0:
        fail("CUDA context", "initcuda returned CUresult %d" % status,
             "the driver is there but refused to create a context. 100 means "
             "no device; 999 or 3 usually a driver that needs a reboot after "
             "an update. Run nvidia-smi and check the GPU is not in use by "
             "another exclusive process.")
    ok("CUDA context", "created")


def doctor_kernel(n: int, out):
    i = threadIdx.x + blockIdx.x * blockDim.x  # noqa: F821 -- see check_kernel
    if i < n:
        out[i] = 2.0 * i


def check_kernel(hybridcuda, device_target):
    import numpy

    # A kernel sees the names of the module it is written in, not the locals
    # of whatever function defined or compiled it -- an import inside this
    # function would be invisible to doctor_kernel. hybcuda cannot be imported
    # at the top of this file either, since it comes with hybridcuda and the
    # checks above must run without it. So its names are put in this module's
    # globals now, which is where a kernel looks.
    import hybcuda
    for name in ("threadIdx", "blockIdx", "blockDim"):
        globals()[name] = getattr(hybcuda, name)

    try:
        hc = hybridcuda.processfunction(doctor_kernel)
        hc = hybridcuda.cudajitcode(hc)
        hc = hybridcuda.ptxlinkcode(hc)
        n = 1000
        out = numpy.zeros(n)
        hybridcuda.launch(hc, 4, 1, 1, 256, 1, 1, 0, 0, n, out)
    except Exception as exc:  # noqa: BLE001 -- reported, with its message
        fail("kernel", "%s: %s" % (type(exc).__name__, str(exc).splitlines()[0]),
             "this is the message of the step that failed. If it mentions "
             "\"unsupported toolchain\" or error 222, the driver is older than "
             "the NVRTC in use: update the driver.")
    if not numpy.array_equal(out, 2.0 * numpy.arange(n)):
        fail("kernel", "ran, but computed the wrong values",
             "please report this, with the output of this script.")
    match = re.search(r"^\.target\s+(\S+)", hc.get("ptx", ""), re.MULTILINE)
    target = match.group(1) if match else "unknown"
    ok("kernel", "transcoded, compiled for %s, ran, result checked" % target)
    if device_target and target not in (device_target, "unknown"):
        # Not a failure -- the kernel ran -- but a GPU newer than NVRTC knows
        # is compiled for the newest architecture NVRTC does know.
        print("         note: the GPU is %s; NVRTC compiled for the closest "
              "architecture it supports." % device_target)


def main():
    print("Checking this machine for the hybridcuda samples:\n")
    check_python()
    check_numpy()
    device_target = check_gpu()
    hybridcuda = check_import()
    check_context(hybridcuda)
    check_kernel(hybridcuda, device_target)
    print("\nReady. Run every sample with:  python run_all.py")


if __name__ == "__main__":
    main()
