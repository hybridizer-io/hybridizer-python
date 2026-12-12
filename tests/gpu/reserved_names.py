# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Python names the target reserves: renamed in the generated code, and only
there.

    PYTHONPATH=src python tests/gpu/reserved_names.py               # the cases
    PYTHONPATH=src python tests/gpu/reserved_names.py --all-names   # and every name

A kernel may call itself `kernel`, a parameter `double` and a local `INT_MIN`:
they are Python names. The transcoder renames each name the target reserves
to __hyb_<name> (transcoder/ReservedNames.h), and leaves every other name, and
so every other kernel's source, as it was. What is checked:

- each kernel of tests/fixtures/_reserved_kernels.py is transcoded for CUDA,
  HIP, Metal and Metal's single precision, with the names that target
  reserves renamed, kernelname still the Python name, and entrypoint the
  name of the generated entry point when, and only when, it is not;
- a message about a renamed name gives the name as the user wrote it, and a
  name beginning with __hyb is refused, by name;
- each kernel is compiled and launched on the backend init() picks, on
  Metal in single precision too, with the right result -- under
  HYBRIDIZER_BACKEND=python it runs in the interpreter, where it shows that
  nothing there reads the generated name.

Transcoding needs no GPU; launching needs the backend init() picks, and is
skipped, saying why, when there is none.

--all-names tries every name the backend in use reserves (read from
native/core/TargetDialect.h, native/backends/CLibraryNames.h and the backend's
dialect) as a local, a parameter, a local lambda and the kernel's name, and
compiles and launches each: about four compilations a name, so minutes on
Metal and longer with NVRTC or hiprtc. It is the check of the lists that
were not measured on a device of their own (CUDA's and HIP's).

Exit code: 0 when every test passed.
"""

import importlib
import keyword
import os
import re
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for path in (os.path.join(ROOT, "src"), os.path.join(ROOT, "tests", "fixtures")):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402

import hybridizer as h  # noqa: E402
from hybridizer import threadIdx  # noqa: E402

import _reserved_kernels as rk  # noqa: E402

# (target, precision) of each generated source checked.
SETS = (("cuda", None), ("hip", None), ("metal", None), ("metal", "single"))

# The names each case must have renamed, on every target; METAL_ONLY are
# reserved by Metal alone and left as they are for CUDA and HIP.
RENAMED = {
    rk.kernel: ("kernel",),
    rk.template: ("template",),
    rk.int2: ("int2",),
    rk.INT_MIN: ("INT_MIN",),
    rk.hybpython: ("hybpython",),
    rk.parameters: ("device", "this", "double"),
    rk.typed_array: ("private",),
    rk.locals_: ("INT_MIN", "UINT_MAX", "new", "half", "return_t"),
    rk.builtins_: ("min", "max", "abs"),
    rk.flow: ("auto", "static", "extern", "operator", "volatile", "friend", "mutable"),
    rk.shared_: ("volatile", "volatile__view", "volatile__cells"),
    rk.calls: ("union", "delete", "signed"),
    rk.plain: (),
}
METAL_ONLY = {"kernel", "device", "half"}

# The name a generated entry point is declared with, on every target.
ENTRY = re.compile(r"(?:__global__|kernel) void (\w+) \(")

N = 8


def transcode(function, target, precision):
    options = {"precision": precision} if precision else {}
    return h.processfunction(function, target=target, **options)


def launch(kernel, n, *args):
    h.launch(kernel, 1, 1, 1, n, 1, 1, 0, 0, *args)


# Kernels this file refuses or mis-spells on purpose. Defined at the top level
# of a real file: the transcoder reads a function's source through inspect.

def __hyb_named(n, out):  # noqa: N807
    out[0] = 1.0


def generated_local(n, out):
    __hyb_value = 1.0
    out[0] = __hyb_value


def generated_parameter(n, __hybrid):
    __hybrid[0] = 1.0


def comprehension(n, out):
    out[0] = len([register for register in range(n)])


def comprehension_plain(n, out):
    out[0] = len([value for value in range(n)])


def lambda_over_name(n, out):
    template = 1.0
    template = lambda v: v  # noqa: E731
    out[0] = template(2.0)


class Transcoded(unittest.TestCase):
    """What the transcoder writes, for every target. No GPU needed."""

    def test_reserved_names_renamed(self):
        for target, precision in SETS:
            for label, function, _, _ in rk.CASES:
                with self.subTest(target=target, precision=precision, case=label):
                    if function is rk.typed_array and precision == "single":
                        continue  # refused: test_messages_use_python_names
                    hc = transcode(function, target, precision)
                    source = hc["source"]
                    renamed = [name for name in RENAMED[function]
                               if target == "metal" or name.split("__")[0] not in METAL_ONLY]
                    for name in renamed:
                        self.assertRegex(source, r"\b__hyb_%s\b" % name)
                    for name in set(RENAMED[function]) - set(renamed):
                        self.assertNotIn("__hyb_" + name, source)
                    self.assertEqual(hc["kernelname"], function.__name__)
                    entry = ENTRY.findall(source)
                    self.assertEqual(len(entry), 1, source)
                    if entry[0] == function.__name__:
                        self.assertNotIn("entrypoint", hc)
                    else:
                        self.assertEqual(entry[0], "__hyb_" + function.__name__)
                        self.assertEqual(hc["entrypoint"], entry[0])
                    if precision == "single":
                        self.assertNotIn("__hyb", " ".join(hc["argnames"]))

    def test_no_reserved_name_no_change(self):
        """A kernel with nothing to rename is written as it was: its names as
        spelled, and no entrypoint. tests/source/golden_dump.py --check holds
        every recorded kernel to the byte."""
        for target, precision in SETS:
            with self.subTest(target=target, precision=precision):
                hc = transcode(rk.plain, target, precision)
                self.assertNotIn("entrypoint", hc)
                self.assertIn(" plain (", hc["source"])
                self.assertRegex(hc["source"], r"\bvalue = ")
                self.assertEqual(re.findall(r"__hyb_(?!tid|bid|bdim|gdim\b)\w+", hc["source"]), [])

    def test_messages_use_python_names(self):
        with self.assertRaisesRegex(RuntimeError, r"annotation of 'private'") as caught:
            transcode(rk.typed_array, "metal", "single")
        self.assertNotIn("__hyb", str(caught.exception))
        with self.assertRaisesRegex(RuntimeError, r"binding a lambda to 'template'") as caught:
            h.processfunction(lambda_over_name, target="cuda")
        self.assertNotIn("__hyb", str(caught.exception))

    def test_generated_prefix_refused(self):
        # From globals(): written in this class, __hyb_named would be mangled.
        for function, name in ((globals()["__hyb_named"], "__hyb_named"),
                               (generated_local, "__hyb_value"), (generated_parameter, "__hybrid")):
            for target, precision in SETS:
                with self.subTest(name=name, target=target, precision=precision):
                    with self.assertRaisesRegex(RuntimeError, r"'%s' in %s: a name beginning with "
                                                r"__hyb is reserved" % (name, function.__name__)):
                        transcode(function, target, precision)

    def test_comprehension_refused_alike(self):
        """Not supported either way; renaming its target changes nothing."""
        for function in (comprehension, comprehension_plain):
            with self.assertRaisesRegex(RuntimeError, r"not implemented: list comprehension$"):
                h.processfunction(function, target="cuda")


class Launched(unittest.TestCase):
    """Each kernel compiled and launched on the backend init() picks."""

    backend = None
    why = None

    @classmethod
    def setUpClass(cls):
        try:
            cls.backend = h.init()
        except Exception as exc:  # noqa: BLE001 -- said, and the class skipped
            cls.why = str(exc).split("\n")[0]

    def setUp(self):
        if self.backend is None:
            self.skipTest("no usable backend: %s" % self.why)

    def run_cases(self, dtype, precision=None):
        for label, function, arguments, expected in rk.CASES:
            if precision == "single" and function is rk.typed_array:
                continue
            with self.subTest(backend=self.backend, precision=precision, case=label):
                options = {"precision": precision} if precision else {}
                kernel = h.compile(h.processfunction(function, **options))
                self.assertEqual(kernel["kernelname"], function.__name__)
                args = arguments(N, dtype)
                launch(kernel, N, *args)
                np.testing.assert_array_equal(args[1], np.array(expected(N), dtype))

    def test_results(self):
        self.run_cases(np.float64)

    def test_results_single(self):
        if self.backend != "metal":
            self.skipTest("single precision is Metal's")
        self.run_cases(np.float32, "single")

    def test_launch_messages_use_python_names(self):
        kernel = h.compile(h.processfunction(rk.kernel))
        with self.assertRaisesRegex(TypeError, r"kernel 'kernel' takes 2 argument") as caught:
            launch(kernel, N, N)
        self.assertNotIn("__hyb", str(caught.exception))
        if self.backend == "metal":
            kernel = h.compile(h.processfunction(rk.parameters, precision="single"))
            with self.assertRaisesRegex(RuntimeError, r"Parameter 'device' contains a float64") as caught:
                launch(kernel, N, N, np.zeros(N), 1.0, 1.0)
            self.assertNotIn("__hyb", str(caught.exception))

    def test_old_dict_without_entrypoint(self):
        """A dict from before entrypoint existed: launched by kernelname."""
        kernel = h.compile(h.processfunction(rk.plain))
        kernel = {key: value for key, value in kernel.items() if key != "entrypoint"}
        out = np.zeros(N)
        launch(kernel, N, N, out)
        np.testing.assert_array_equal(out, np.arange(N) + 1.0)


# ---------------------------------------------------------------------------
# --all-names
# ---------------------------------------------------------------------------

# Where each backend's names are listed, beyond CommonReservedNames().
LISTS = {
    "cuda": [("native/backends/CLibraryNames.h", "#define HYBPY_C_LIBRARY_RESERVED", None),
             ("native/backends/cuda/CudaBackend.cpp", "kCudaReserved[] = {", "nullptr")],
    "hip": [("native/backends/CLibraryNames.h", "#define HYBPY_C_LIBRARY_RESERVED", None),
            ("native/backends/hip/HipBackend.cpp", "kHipReserved[] = {", "nullptr")],
    "metal": [("native/backends/metal/MetalDialect.cpp", "kMetalReserved[] = {", "nullptr")],
}


def listed_names(backend):
    """The names `backend` renames, as the sources list them."""
    sources = [("native/core/TargetDialect.h", "CommonReservedNames()", "nullptr")]
    names = []
    for path, start, end in sources + LISTS.get(backend, []):
        with open(os.path.join(ROOT, path), encoding="utf-8") as f:
            text = f.read()
        text = text[text.index(start) + len(start):]
        if end is not None:
            text = text[:text.index(end)]
        text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
        names += re.findall(r'"([A-Za-z_]\w*)"', text)
    return [n for n in dict.fromkeys(names) if not keyword.iskeyword(n)]


POSITIONS = textwrap.dedent("""\
    from hybridizer import threadIdx as _tid

    def local(n, a):
        i = _tid.x
        {0} = i + 1.0
        if i < n:
            a[i] = {0} * 2.0

    def parameter(n, {0}):
        i = _tid.x
        if i < n:
            {0}[i] = i * 2.0 + 2.0

    def lambda_(n, a):
        i = _tid.x
        {0} = lambda v: v + 1.0
        if i < n:
            a[i] = {0}(i) * 2.0

    def {0}(n, a):
        i = _tid.x
        if i < n:
            a[i] = i * 2.0 + 2.0

    NAMED = {0}
    """)


def all_names(backend):
    """Every listed name in every position: the number that failed."""
    names = listed_names(backend)
    print("--all-names: %d names on %s, 4 positions each" % (len(names), backend))
    failed = 0
    expected = np.arange(N) * 2.0 + 2.0
    with tempfile.TemporaryDirectory() as directory:
        sys.path.insert(0, directory)
        for k, name in enumerate(names):
            module = "_reserved_name_%d" % k
            with open(os.path.join(directory, module + ".py"), "w", encoding="utf-8") as f:
                f.write(POSITIONS.format(name))
            functions = importlib.import_module(module)
            for position in ("local", "parameter", "lambda_", "NAMED"):
                out = np.zeros(N)
                try:
                    kernel = h.compile(h.processfunction(getattr(functions, position)))
                    launch(kernel, N, N, out)
                    verdict = "ok" if np.array_equal(out, expected) else "WRONG %s" % out.tolist()
                except Exception as exc:  # noqa: BLE001 -- each one reported
                    errors = re.findall(r"error: [^\n]*", str(exc))
                    verdict = (errors[0] if errors else str(exc).split("\n")[0])[:200]
                if verdict != "ok":
                    failed += 1
                    print("  %s as %s: %s" % (name, position.rstrip("_").lower(), verdict))
    print("--all-names: %d failure(s)" % failed)
    return failed


if __name__ == "__main__":
    every = "--all-names" in sys.argv
    if every:
        sys.argv.remove("--all-names")
    failed = not unittest.main(exit=False).result.wasSuccessful()
    if every:
        failed = bool(all_names(h.init())) or failed
    sys.exit(1 if failed else 0)
