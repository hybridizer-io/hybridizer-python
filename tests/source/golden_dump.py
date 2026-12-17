# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The CUDA source the transcoder generates, recorded, so a refactor can prove
it changed nothing.

    python tests/source/golden_dump.py            # rewrite tests/source/golden/
    python tests/source/golden_dump.py --check    # compare with tests/source/golden/, exit 1 on a difference
    python tests/source/golden_dump.py --check --reverse   # the same, kernels in reverse order

Every kernel the tests and samples transcode goes through processfunction:

  coverage   each case registered in tests/gpu/coverage.py
  endtoend   each module-level function tests/gpu/gpu_endtoend.py hands to
             hybridkernel() or processfunction()
  samples    each module-level function decorated with @parallel or passed to Kernel()
  reserved   each case of tests/fixtures/_reserved_kernels.py: Python names
             the targets reserve, renamed in the generated code

Each is transcoded for every target, and for Metal a second time with
precision="single", recorded as a set of its own, metal-single (SETS). For a
kernel that transcodes, hc["source"] goes to golden/<set>/<group>/<slug>.cu
(.metal for Metal) and kernelname, argtypes and raises to
golden/<set>/<group>.json, with argdirections for a kernel that has an In or
an Out parameter, precision for a single-precision one, and entrypoint for one
whose entry point is not spelled like its Python name -- except that a set
other than the first whose source is the same as the first's is only marked
"same as cuda" in its index. For one the
transcoder refuses, the message goes to the index instead: a refusal is
behaviour too, and a refactor that turns one into a different refusal, or into
generated code, has changed something.

Nothing is compiled or launched, so this needs the built extension and no GPU.
It is the guard for refactors of the transcoder and the runtime header: the
source has to stay identical to the byte while the code that writes it is
reorganised. When a change is meant to alter the generated code,
rewrite the files in the same commit, and the diff of tests/source/golden/ is the
review of what changed.

Two things are normalised, and nothing else:
  - the pointer a lambda's name and include guard are made from when it has no
    name of its own (KernelWriter.cpp, "lambda_%p"), which differs from run
    to run; each distinct pointer becomes P0, P1... in order of first
    appearance. No recorded kernel takes that path today;
  - paths: the file in each raises entry becomes its base name, and the path
    of this checkout becomes <src> anywhere it appears. The base name stays:
    renaming coverage.py or gpu_endtoend.py rewrites their indexes.

Line numbers are part of the output: they are in each raises entry and in
some generated names (__hyb_slice_<line>_<n>). Editing tests/gpu/coverage.py,
gpu_endtoend.py, a sample or tests/fixtures/_reserved_kernels.py moves them, so
rewrite the files in that commit too.

--reverse transcodes the kernels in the opposite order. The output must not
change: if it does, one call to processfunction is leaking state into the
next.
"""

import ast
import difflib
import importlib.util
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
SRC = os.path.dirname(TESTS)
SAMPLES = os.path.join(SRC, "samples")
GOLDEN = os.path.join(HERE, "golden")
PACKAGES = os.path.join(SRC, "src")
GPU_TESTS = os.path.join(TESTS, "gpu")
FIXTURES = os.path.join(TESTS, "fixtures")

# Every target is recorded, and Metal's single precision as a set of its own:
# (directory, target, precision). The first is recorded in full; for the
# others a kernel whose source is the same as the first's is marked so in the
# index rather than written again, and only a source that differs gets a file.
SETS = (
    ("cuda", "cuda", None),
    ("hip", "hip", None),
    ("metal", "metal", None),
    ("metal-single", "metal", "single"),
)
TARGETS = tuple(name for name, _, _ in SETS)

# The extension of a recorded source file, by set.
EXTENSIONS = {"metal": ".metal", "metal-single": ".metal"}

# The in-place build (src/), the tests' helper modules (coverage.py imports
# _device_functions), and the samples' common.py. Not tests/gpu: its
# coverage.py would shadow the coverage package from PyPI.
for path in (PACKAGES, FIXTURES, SAMPLES):
    if path not in sys.path:
        sys.path.insert(0, path)

import hybridizer  # noqa: E402

GROUPS = ("coverage", "endtoend", "samples", "reserved")


# ---------------------------------------------------------------------------
# finding the kernels
# ---------------------------------------------------------------------------


def load(path, name):
    """Import a file under a name of our choosing.

    tests/gpu/coverage.py would otherwise be shadowed by, or shadow, the coverage
    package from PyPI. Registered in sys.modules before it runs, because the
    transcoder finds a function's module, and reads its source, through it.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def called_with(path, callees):
    """Names passed as the first argument to any of `callees`, in source order.

    A callee is matched by its last name, so hybridizer.processfunction(f) and
    processfunction(f) both count.
    """
    with open(path, "r", encoding="utf-8") as source:
        tree = ast.parse(source.read(), path)
    names = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        callee = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if callee in callees and isinstance(node.args[0], ast.Name):
            names.append((node.lineno, node.args[0].id))
    seen, ordered = set(), []
    for _, name in sorted(names):
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def module_functions(module, names):
    """The names that are functions defined at the top level of `module`.

    A function defined inside another one (gpu_endtoend's run_misuse has a
    few) is not reachable by name and is left out; so is a loop variable.
    Both are returned, so the caller can say how many were skipped.
    """
    found, skipped = [], []
    for name in names:
        fn = getattr(module, name, None)
        if callable(fn) and getattr(fn, "__module__", None) == module.__name__:
            found.append((name, fn))
        else:
            skipped.append(name)
    return found, skipped


# Kept alive for the life of the process: see scramble().
_BALLAST = []


def scramble():
    """Move the test modules' functions around in memory, by HYBRIDIZER_SCRAMBLE.

    The generated source must not depend on where the Python objects it is
    made from happen to sit. It did: device functions were emitted in the
    order of their PyObject* addresses, which matched on every machine the
    tests ran on until a GitHub runner put two of them the other way round.
    With HYBRIDIZER_SCRAMBLE=<n>, objects of n-dependent sizes are allocated
    between importing the helper modules, in an n-dependent order, so that
    one machine can try several layouts. tests/verify.py runs a few.
    """
    seed = int(os.environ.get("HYBRIDIZER_SCRAMBLE", "0") or 0)
    if not seed:
        return
    import importlib
    order = ["_device_inner", "_device_functions"]
    if seed % 2:
        order.reverse()
    for k, name in enumerate(order):
        _BALLAST.append([bytearray((seed * 7919 + k * 104729) % 4093 + 1)
                         for _ in range((seed * 31 + k) % 257 + 1)])
        importlib.import_module(name)


def kernels():
    """(group, label, function) for every kernel, and the names skipped."""
    out, skipped = [], []

    scramble()
    coverage = load(os.path.join(GPU_TESTS, "coverage.py"), "_golden_coverage")
    for entry in coverage.CASES:
        out.append(("coverage", entry[0], entry[1]))

    path = os.path.join(GPU_TESTS, "gpu_endtoend.py")
    endtoend = load(path, "_golden_endtoend")
    found, missed = module_functions(
        endtoend, called_with(path, ("hybridkernel", "processfunction")))
    out += [("endtoend", name, fn) for name, fn in found]
    skipped += ["gpu_endtoend.py:" + name for name in missed]

    for folder in sorted(os.listdir(SAMPLES)):
        directory = os.path.join(SAMPLES, folder)
        if not os.path.isdir(directory) or folder.startswith((".", "_")):
            continue
        for filename in sorted(os.listdir(directory)):
            if not filename.endswith(".py"):
                continue
            path = os.path.join(directory, filename)
            stem = filename[:-3]
            module = load(path, "_golden_sample_" + re.sub(r"\W", "_", folder + "_" + stem))
            found, missed = module_functions(module, called_with(path, ("Kernel",)))
            # Each separate prange loop or nest contributes one kernel.
            for name, fn in sorted(vars(module).items()):
                if getattr(fn, "__module__", None) == module.__name__ and hasattr(fn, "lowered"):
                    if isinstance(fn.lowered, tuple):
                        found.extend((loop.__name__, loop) for loop in fn.lowered)
                    else:
                        found.append((name, fn.lowered))
            out += [("samples", "%s/%s" % (stem, name), fn) for name, fn in found]
            skipped += ["%s/%s:%s" % (folder, filename, name) for name in missed]

    reserved = load(os.path.join(FIXTURES, "_reserved_kernels.py"), "_golden_reserved")
    out += [("reserved", entry[0], entry[1]) for entry in reserved.CASES]

    return out, skipped


# ---------------------------------------------------------------------------
# transcoding and normalising
# ---------------------------------------------------------------------------

_POINTER = re.compile(r"(lambda_|__HYBPYTHON_LAMBDA_GUARD_)((?:0x)?[0-9A-Fa-f]{6,})")


def normalise(text, pointers):
    """Replace lambda pointers and this checkout's path; see the docstring."""
    def stable(match):
        address = match.group(2).lower()
        if address not in pointers:
            pointers[address] = "P%d" % len(pointers)
        return match.group(1) + pointers[address]
    text = _POINTER.sub(stable, text)
    return text.replace(SRC, "<src>")


def slug(label, taken):
    base = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:60].strip("-") or "kernel"
    name, n = base, 2
    while name in taken:
        name = "%s-%d" % (base, n)
        n += 1
    taken.add(name)
    return name


def transcode(label, fn, target, precision=None):
    """(index entry, generated source or None) for one kernel and target."""
    pointers = {}
    # No precision keyword at all for the sets that have none: what they
    # record is what a program that does not pass it gets.
    options = {} if precision is None else {"precision": precision}
    try:
        hc = hybridizer.processfunction(fn, target=target, **options)
    except Exception as exc:  # noqa: BLE001 -- every refusal is recorded
        return {"label": label, "refused": normalise(str(exc), pointers)}, None
    raises = []
    for entry in hc.get("raises", ()):
        entry = list(entry)
        if len(entry) >= 4 and isinstance(entry[3], str):
            entry[3] = os.path.basename(entry[3])
        raises.append([normalise(x, pointers) if isinstance(x, str) else x for x in entry])
    source = normalise(hc["source"], pointers)
    entry = {
        "label": label,
        "target": hc.get("target"),
        "kernelname": hc.get("kernelname"),
        "argtypes": list(hc.get("argtypes", ())),
        "raises": raises,
    }
    # Recorded only for a kernel with an In or an Out, so that the entries of
    # every kernel without one read as they did before the key existed.
    directions = list(hc.get("argdirections", ()))
    if any(d != "inout" for d in directions):
        entry["argdirections"] = directions
    if "precision" in hc:
        entry["precision"] = hc["precision"]
    if "entrypoint" in hc:
        entry["entrypoint"] = hc["entrypoint"]
    return entry, source


def generate(reverse=False):
    """{(target, group): (index, {filename: source})}, and the names skipped."""
    found, skipped = kernels()
    order = list(reversed(found)) if reverse else found
    results = {}
    for name, target, precision in SETS:
        for group, label, fn in order:
            results[(name, group, label, id(fn))] = transcode(label, fn, target, precision)

    first = TARGETS[0]
    out = {}
    for target in TARGETS:
        taken = {g: set() for g in GROUPS}
        for g in GROUPS:
            out[(target, g)] = ([], {})
        for group, label, fn in found:       # always written in source order
            entry, source = results[(target, group, label, id(fn))]
            index, files = out[(target, group)]
            name = slug(label, taken[group])
            entry = dict(entry, slug=name)
            if source is not None:
                if target != first and source == results[(first, group, label, id(fn))][1]:
                    entry["source"] = "same as %s" % first
                else:
                    files[name + EXTENSIONS.get(target, ".cu")] = source
            index.append(entry)
    return out, skipped


# ---------------------------------------------------------------------------
# writing and checking
# ---------------------------------------------------------------------------


def index_text(index):
    return json.dumps(index, indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def write(out):
    for (target, group), (index, files) in out.items():
        directory = os.path.join(GOLDEN, target, group)
        if os.path.isdir(directory):
            shutil.rmtree(directory)
        if files:
            os.makedirs(directory)
        for name, source in files.items():
            with open(os.path.join(directory, name), "w", encoding="utf-8", newline="") as f:
                f.write(source)
        os.makedirs(os.path.join(GOLDEN, target), exist_ok=True)
        with open(os.path.join(GOLDEN, target, group + ".json"), "w", encoding="utf-8", newline="") as f:
            f.write(index_text(index))


def read(path):
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return f.read()
    except OSError:
        return None


def check(out, show=3):
    """The number of differences, each printed; the first `show` as diffs."""
    problems = []
    for (target, group), (index, files) in out.items():
        directory = os.path.join(GOLDEN, target, group)
        recorded = read(os.path.join(GOLDEN, target, group + ".json"))
        if recorded != index_text(index):
            problems.append(("%s/%s.json" % (target, group), recorded or "", index_text(index)))
        on_disk = set(os.listdir(directory)) if os.path.isdir(directory) else set()
        for name in sorted(on_disk | set(files)):
            old, new = read(os.path.join(directory, name)), files.get(name)
            if old != new:
                problems.append(("%s/%s/%s" % (target, group, name), old or "", new or ""))

    for n, (name, old, new) in enumerate(problems):
        if n < show:
            print("--- differs: %s" % name)
            diff = difflib.unified_diff(old.splitlines(), new.splitlines(),
                                        "recorded", "generated", lineterm="", n=2)
            for line in list(diff)[:40]:
                print("    " + line)
        else:
            print("--- differs: %s" % name)
    return len(problems)


def main(argv):
    out, skipped = generate(reverse="--reverse" in argv)
    for target in TARGETS:
        indexes = [out[(target, g)][0] for g in GROUPS]
        total = sum(len(index) for index in indexes)
        refused = sum(1 for index in indexes for e in index if "refused" in e)
        same = sum(1 for index in indexes for e in index if e.get("source", "").startswith("same as"))
        summary = ", ".join("%s %d" % (g, len(out[(target, g)][0])) for g in GROUPS)
        print("%s: %d kernels (%s): %d transcoded, %d refused%s" % (
            target, total, summary, total - refused, refused,
            "" if target == TARGETS[0] else "; %d with the same source as %s" % (same, TARGETS[0])))
    if skipped:
        print("not reachable by name, so not recorded: %s" % ", ".join(skipped))

    if "--check" in argv:
        n = check(out)
        if n:
            print("%d file(s) differ from tests/source/golden; if the change is "
                  "intended, run tests/source/golden_dump.py and commit the result" % n)
            return 1
        print("generated source matches tests/source/golden")
        return 0

    write(out)
    print("wrote %s" % os.path.relpath(GOLDEN, SRC))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
