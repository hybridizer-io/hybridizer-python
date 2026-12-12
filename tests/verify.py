# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The whole verification sweep, in one command, on Linux or Windows.

    python tests/verify.py                 # all five stages
    python tests/verify.py --skip-gpu      # only the two that need no device
    python tests/verify.py --arch sm_89    # override the compute capability

Five stages, in the order that puts the cheapest first:

  1  hybast round-trip     Python -> JSON -> C++ AST, 80 checks. No CUDA.
  2  offline nvcc          hybpython.cuh compiled host+device by nvcc, which
                           which is how an offline build compiles it.
                           Needs the toolkit, not a device.
  3  gpu end-to-end        saxpy, a block-wide barrier and mandelbrot, each
                           transcoded, JITed, launched and checked against a
                           CPU reference.
  4  coverage matrix       one small kernel per language feature, each result
                           compared with a value computed by this interpreter.
  5  golden source         the CUDA generated for every kernel above, compared
                           with tests/source/golden (golden_dump.py --check).

Exit code is the number of failed stages, so zero means everything the machine
could run, ran.

This replaced a bash script that lived outside the repository and only ran on
one machine. Which is to say: every "verified on an RTX 3060 Ti" in this
project's history was produced by something nobody else could run. That is
what this file is for.

The compute capability is read from the device, so the same command targets
sm_86 on one machine and sm_89 on another rather than hardcoding whichever
card the author had.
"""

import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
PACKAGES = os.path.join(SRC, "src")   # the Python sources and the in-place build


def runtime_header_dir():
    """Where hybpython.cuh is, for nvcc's -I in stage 2.

    The package directory, in a checkout and in an unpacked sdist alike.
    """
    for candidate in (os.path.join(SRC, "src", "hybridizer", "include"),):
        if os.path.isfile(os.path.join(candidate, "hybpython.cuh")):
            return os.path.abspath(candidate)
    return None

IS_WINDOWS = sys.platform == "win32"

RESULTS = []


def run(cmd, cwd=None, env=None):
    """Run a command, returning (returncode, combined output)."""
    merged = dict(os.environ)
    merged.update(env or {})
    try:
        p = subprocess.run(cmd, cwd=cwd, env=merged, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
    except OSError as exc:
        return None, str(exc)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def stage(number, name):
    def wrap(fn):
        def go(*a, **kw):
            print("#" * 12, "%d. %s" % (number, name), "#" * 12)
            verdict, detail = fn(*a, **kw)
            if verdict == "skip":
                print("  SKIPPED: %s" % detail)
            elif verdict:
                print("  ok%s" % (("  " + detail) if detail else ""))
            else:
                print("  FAILED: %s" % detail)
            print()
            RESULTS.append((name, verdict))
            return verdict
        return go
    return wrap


def compute_capability():
    """sm_NN for the first device, or None when nvidia-smi says nothing."""
    code, out = run(["nvidia-smi", "--query-gpu=compute_cap",
                     "--format=csv,noheader"])
    if code != 0:
        return None
    match = re.search(r"(\d+)\.(\d+)", out)
    return "sm_%s%s" % (match.group(1), match.group(2)) if match else None


# ---------------------------------------------------------------------------
# 1. the hybast round-trip
# ---------------------------------------------------------------------------


def roundtrip_command(outdir):
    """The compiler invocation for ast_roundtrip, per toolchain.

    sysconfig is what says where this interpreter's headers and import library
    are, because a relocatable build (uv, python-build-standalone) has no
    usable prefix compiled in.
    """
    include = sysconfig.get_paths()["include"]
    if not os.path.isfile(os.path.join(include, "Python.h")):
        return None, "no Python.h under %s -- no dev headers" % include

    sources = [os.path.join(HERE, "native", "ast_roundtrip.cpp"),
               os.path.join(SRC, "native", "ast", "HybAst.cpp")]
    includes = [os.path.join(SRC, "native"), os.path.join(SRC, "third_party")]

    if IS_WINDOWS:
        # MSVC, and the import library that ships under <prefix>/libs.
        libs = os.path.join(sys.base_prefix, "libs")
        if not os.path.isdir(libs):
            return None, "no import library directory under %s" % libs
        exe = os.path.join(outdir, "ast_roundtrip.exe")
        return ([os.environ.get("CXX", "cl"), "/nologo", "/std:c++14", "/EHsc"] +
                ["/I" + d for d in includes] + ["/I" + include] + sources +
                ["/Fe:" + exe, "/Fo:" + outdir + os.sep,
                 "/link", "/LIBPATH:" + libs]), exe

    libdir = sysconfig.get_config_var("LIBDIR")
    version = sysconfig.get_config_var("VERSION")
    exe = os.path.join(outdir, "ast_roundtrip")
    return ([os.environ.get("CXX", "c++"), "-std=c++14", "-g", "-O0"] +
            ["-I" + d for d in includes] + ["-I" + include] + sources +
            ["-L" + libdir, "-lpython" + version,
             "-Wl,-rpath," + libdir, "-o", exe]), exe


@stage(1, "hybast round-trip")
def check_roundtrip():
    outdir = tempfile.mkdtemp()
    cmd, exe = roundtrip_command(outdir)
    if cmd is None:
        return "skip", exe   # the reason, when cmd is None
    print("  %s" % ("MSVC" if IS_WINDOWS else "POSIX"), "toolchain:", cmd[0])

    code, out = run(cmd, cwd=outdir)
    if code is None:
        return "skip", "could not run %s: %s" % (cmd[0], out)
    if code != 0:
        return False, "compile failed:\n%s" % tail(out, 25)

    if IS_WINDOWS:
        # The linked binary needs pythonXY.dll beside it. Putting base_prefix
        # on PATH is not enough for a Store-installed interpreter: the package
        # directory refuses loads from an unpackaged executable, which comes
        # back as 0xC0000022 with no output at all.
        dll = "python%d%d.dll" % sys.version_info[:2]
        try:
            shutil.copy2(os.path.join(sys.base_prefix, dll), outdir)
        except OSError as exc:
            return "skip", "could not copy %s next to the exe: %s" % (dll, exc)

    # A relocatable interpreter needs telling where its stdlib is, or
    # Py_Initialize dies on "No module named 'encodings'".
    code, out = run([exe, PACKAGES], env={"PYTHONHOME": sys.base_prefix})
    if code != 0:
        # In hex as well: a Windows loader failure exits with a status like
        # 0xC0000135 and prints nothing, so the decimal alone says nothing and
        # the output is empty.
        return False, "exit code %s (0x%08X)\n%s" % (code, code & 0xFFFFFFFF,
                                                     tail(out, 25))
    checks = re.search(r"(\d+)\s+check", out)
    return True, "%s checks" % (checks.group(1) if checks else "?")


# ---------------------------------------------------------------------------
# 2. offline nvcc
# ---------------------------------------------------------------------------


@stage(2, "offline nvcc, host + device")
def check_offline(arch):
    outdir = tempfile.mkdtemp()
    out_exe = os.path.join(outdir, "offline_check" + (".exe" if IS_WINDOWS else ""))
    cuh = runtime_header_dir()
    if cuh is None:
        return "skip", "no hybpython.cuh in the package"
    cmd = ["nvcc", "-std=c++14", "-arch=" + arch, "-I" + cuh,
           "-o", out_exe, os.path.join(HERE, "native", "offline_check.cu")]
    code, out = run(cmd, cwd=outdir)
    if code is None:
        return "skip", "no nvcc on PATH (%s)" % out
    if code != 0:
        return False, tail(out, 30)
    return True, arch


# ---------------------------------------------------------------------------
# 3 and 4. the device stages
# ---------------------------------------------------------------------------


def build_extension():
    code, out = run([sys.executable, "setup.py", "build_ext", "--inplace"],
                    cwd=SRC)
    return code, out


@stage(3, "gpu end-to-end")
def check_endtoend():
    code, out = build_extension()
    if code != 0:
        return False, "building the extension failed:\n%s" % tail(out, 30)
    code, out = run([sys.executable, os.path.join(HERE, "gpu", "gpu_endtoend.py")],
                    cwd=SRC, env={"PYTHONPATH": PACKAGES})
    print(indent(interesting(out)))
    return code == 0, "" if code == 0 else "see above"


@stage(4, "language coverage")
def check_coverage():
    code, out = run([sys.executable, os.path.join(HERE, "gpu", "coverage.py")],
                    cwd=SRC, env={"PYTHONPATH": PACKAGES})
    for line in out.splitlines():
        if ("cases work" in line or "record matches" in line
                or "RECORD MISMATCH" in line or line.startswith("   ")):
            print("  " + line.rstrip())
    return code == 0, "" if code == 0 else "see above"


@stage(5, "golden source")
def check_golden():
    # Four memory layouts, not one: the source must not depend on where the
    # functions it is made from sit (see golden_dump.scramble).
    for seed in ("0", "1", "2", "3"):
        code, out = run([sys.executable, os.path.join(HERE, "source", "golden_dump.py"), "--check"],
                        cwd=SRC, env={"PYTHONPATH": PACKAGES, "HYBRIDIZER_SCRAMBLE": seed})
        if code != 0:
            print(indent("\n".join(l for l in out.splitlines() if l.strip())[-4000:]))
            return False, "differs with HYBRIDIZER_SCRAMBLE=%s, see above" % seed
    print(indent("\n".join(l for l in out.splitlines() if l.strip())[-4000:]))
    return True, "the same under four memory layouts"


# ---------------------------------------------------------------------------


def tail(text, n):
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join("    " + l for l in lines[-n:])


def interesting(text):
    """The stage lines of gpu_endtoend, without the build chatter."""
    skip = ("creating", "copying", "running", "building", "gcc", "cc1plus",
            "x86_64", "cl ", "warning")
    return "\n".join(l for l in text.splitlines()
                     if l.strip() and not l.startswith(skip))


def indent(text):
    return "\n".join("  " + l for l in text.splitlines())


def main():
    # A compiler on a French Windows writes its diagnostics in the OEM code
    # page, and printing them through a redirected cp1252 stdout raised
    # UnicodeEncodeError -- so the sweep died while reporting someone else's
    # error. Replace what cannot be encoded rather than lose the report.
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass

    args = sys.argv[1:]
    skip_gpu = "--skip-gpu" in args
    arch = None
    if "--arch" in args:
        arch = args[args.index("--arch") + 1]

    print("python     ", sys.version.split()[0], "on", sys.platform)
    detected = compute_capability()
    if arch is None:
        arch = detected or "sm_75"
    print("device     ", detected or "none reported by nvidia-smi")
    print("nvcc target", arch, "" if detected else "(no device; a default)")
    print()

    check_roundtrip()
    check_offline(arch)
    if skip_gpu:
        print("############ 3-5. device stages ############")
        print("  SKIPPED: --skip-gpu")
        print()
    else:
        check_endtoend()
        check_coverage()
        check_golden()

    print("############ summary ############")
    failed = [n for n, v in RESULTS if v is False]
    for name, verdict in RESULTS:
        print("  %-26s %s" % (name, {True: "ok", False: "FAILED"}.get(verdict, "skipped")))
    if failed:
        print("\n%d stage(s) failed: %s" % (len(failed), ", ".join(failed)))
    else:
        print("\nevery stage this machine could run, ran")
    return len(failed)


if __name__ == "__main__":
    sys.exit(main())
