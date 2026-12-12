# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The layering of native/, read from the source: exits 1 on a breach.

    python tests/native/layering_check.py

The rule (docs/architecture.md, "Layers"; the directive in
native/runtime/Backend.h): nothing outside native/backends/ includes a vendor
header or calls a vendor function -- a capability the core needs becomes a
method of hybpy::Backend -- and the layers depend one way only:

    module     -> transcoder, runtime, core
    transcoder -> ast, core
    ast        -> core
    runtime    -> core
    backends   -> runtime, core

A layer is a directory of native/. Each backends/<vendor>/ is a layer of its
own, which no other layer includes, another vendor's included; backends/ by
itself (DynamicLibrary) is what the vendors share. Nothing is built: the
check reads the text, with comments and string literals blanked, so that a
commented-out #include or a "#include" written into generated source counts
for nothing. Code under #if 0 does count.

What it fails on, each reported as file:line, the offending text and the
rule it breaks:

1. A quoted #include / #import from a layer to one it may not include.
   Every include in native/ is written from native/ ("runtime/Backend.h");
   one that resolves neither there nor under third_party/ is refused too,
   since its layer cannot be told.
2. A vendor header -- CUDA's, NVRTC's, HIP's or hiprtc's, an Apple framework
   (<Metal/...>, <Foundation/...>, <objc/...>) -- included outside its own
   vendor's directory, and a dynamic loader (<dlfcn.h>, <windows.h>), which
   is how a vendor library is reached, included outside backends/.
3. Outside backends/: a call to a vendor function (cuMemAlloc, nvrtc...,
   hipMalloc, hiprtc..., MTL..., dlopen, LoadLibrary...), a call to or
   declaration of one of a backend's own functions (Cuda..., Hip...,
   Metal...(), such as MetalDialect()) -- except the registry's seam, each
   backend's <Vendor>BackendInstance() named in runtime/ -- and an
   Objective-C++ source (.mm).

third_party/ holds vendor-neutral header-only libraries (nlohmann/json): a
quoted include that resolves there is allowed from any layer. A system or
standard header in angle brackets is allowed anywhere unless rule 2 names
it. Vendor names in messages, docstrings and kernel-dict keys ("cuda",
"ptx") are user-visible contract, not dependencies, and are not checked.

An exception is an entry of EXCEPTIONS below, with its one-line reason: the
debt that still bends the rule, visible in one place. An exception that no
longer matches anything fails the check as well, so the table cannot rot.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NATIVE = os.path.join(ROOT, "native")
THIRD_PARTY = os.path.join(ROOT, "third_party")
SOURCES = (".h", ".hpp", ".c", ".cpp", ".cc", ".cu", ".m", ".mm")
VENDORS = ("cuda", "hip", "metal")

# The layers each layer may include, besides itself.
ALLOWED = {
    "core": set(),
    "ast": {"core"},
    "transcoder": {"ast", "core"},
    "runtime": {"core"},
    "module": {"transcoder", "runtime", "core"},
    "backends": {"runtime", "core"},
}
for _vendor in VENDORS:
    ALLOWED["backends/" + _vendor] = {"backends", "runtime", "core"}

# Rule 2: the headers each vendor's directory alone includes. Matched against
# the include's path, whatever its delimiters.
VENDOR_HEADERS = {
    "cuda": re.compile(r"^(cuda[\w.]*\.h|cuda/|crt/|nvrtc\.h|nvJitLink\.h|nvPTXCompiler\.h)"),
    "hip": re.compile(r"^(hip/|hip_[\w.]*\.h|hiprtc[\w.]*\.h|amd_comgr/|rocm[\w-]*/)"),
    "metal": re.compile(r"^(Metal/|MetalKit/|MetalPerformanceShaders/|Foundation/|CoreFoundation/|"
                        r"QuartzCore/|IOKit/|objc/)"),
}
LOADER_HEADER = re.compile(r"^(dlfcn\.h|windows\.h|Windows\.h|libloaderapi\.h)$")

# Rule 3.
VENDOR_CALL = re.compile(r"\b(cu[A-Z]\w*|nvrtc[A-Z]\w*|nvJitLink[A-Z]\w*|hip[A-Z]\w*|hiprtc[A-Z]\w*|"
                         r"MTL[A-Z]\w*|dlopen|dlsym|dlclose|LoadLibrary\w*|GetProcAddress|FreeLibrary)\s*\(")
BACKEND_SYMBOL = re.compile(r"\b((?:Cuda|Hip|Metal)[A-Z]\w*)\s*\(")
REGISTRY_SEAM = re.compile(r"^(Cuda|Hip|Metal)BackendInstance$")

INCLUDE = re.compile(r"^[ \t]*#[ \t]*(?:include|import)[ \t]*([<\"])([^>\"]+)[>\"]", re.MULTILINE)

# (file under native/, what it breaks with -- an include's path or a
# symbol's name): why it is tolerated for now. Keep it short; an entry that
# matches nothing is reported, and fails the check, so delete it with the
# debt it describes.
EXCEPTIONS = {
}


def layer_of(path):
    """The layer of a path relative to native/."""
    parts = path.split("/")
    if parts[0] == "backends":
        if len(parts) > 2 and parts[1] in VENDORS:
            return "backends/" + parts[1]
        return "backends"
    return parts[0]


def blank(text):
    """`text` with comments and the contents of string and character
    literals replaced by spaces, newlines kept: offsets and line numbers
    stay those of the file. Raw string literals are not understood; native/
    has none."""
    out = list(text)
    k, n = 0, len(text)
    while k < n:
        c = text[k]
        if text.startswith("//", k):
            while k < n and text[k] != "\n":
                out[k] = " "
                k += 1
        elif text.startswith("/*", k):
            end = text.find("*/", k + 2)
            end = n if end < 0 else end + 2
            for j in range(k, end):
                if text[j] != "\n":
                    out[j] = " "
            k = end
        elif c in "\"'":
            j = k + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            for m in range(k + 1, min(j, n)):
                if text[m] != "\n":
                    out[m] = " "
            k = j + 1
        else:
            k += 1
    return "".join(out)


def include_targets(text, code):
    """(offset, delimiter, path) of each #include / #import that is code.
    The path is read from `text`: `code` has the quoted one blanked."""
    for m in INCLUDE.finditer(code):
        raw = INCLUDE.match(text, m.start())
        if raw is not None:
            yield m.start(), raw.group(1), raw.group(2)


def scan(native=NATIVE, third_party=THIRD_PARTY):
    """Every breach, as (file, key, line, message): the key is what
    EXCEPTIONS matches on."""
    breaches = []
    for directory, subdirs, files in os.walk(native):
        subdirs.sort()
        for name in sorted(files):
            if not name.endswith(SOURCES):
                continue
            path = os.path.join(directory, name)
            rel = os.path.relpath(path, native).replace(os.sep, "/")
            layer = layer_of(rel)
            inside = layer.startswith("backends")
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            code = blank(text)

            def line(offset):
                return code.count("\n", 0, offset) + 1

            def report(key, offset, message):
                breaches.append((rel, key, line(offset), message))

            if name.endswith((".m", ".mm")) and not inside:
                report(name, 0, "an Objective-C source outside backends/: Objective-C is how Metal "
                                "is called, and only a backend calls its vendor")

            for offset, delimiter, target in include_targets(text, code):
                shown = (delimiter + target + (">" if delimiter == "<" else "\""))
                for vendor, pattern in VENDOR_HEADERS.items():
                    if pattern.match(target) and layer != "backends/" + vendor:
                        report(target, offset, "#include %s: a %s header, which only backends/%s/ includes"
                               % (shown, vendor, vendor))
                if LOADER_HEADER.match(target) and not inside:
                    report(target, offset, "#include %s: a dynamic loader, which is how a vendor library "
                                           "is reached; only backends/ includes one" % shown)
                if delimiter == "<":
                    continue
                if os.path.isfile(os.path.join(native, target)):
                    to = layer_of(target)
                    if to != layer and to not in ALLOWED[layer]:
                        report(target, offset, "#include %s: %s may not depend on %s (%s may include: %s)"
                               % (shown, layer, to, layer,
                                  ", ".join(sorted(ALLOWED[layer])) or "nothing else"))
                elif not os.path.isfile(os.path.join(third_party, target)):
                    report(target, offset, "#include %s: not a path from native/ or third_party/, so its "
                                           "layer cannot be told" % shown)

            if inside:
                continue
            for m in VENDOR_CALL.finditer(code):
                report(m.group(1), m.start(), "%s(): a vendor function, called outside backends/; "
                                              "ask hybpy::Backend instead" % m.group(1))
            for m in BACKEND_SYMBOL.finditer(code):
                if layer == "runtime" and REGISTRY_SEAM.match(m.group(1)):
                    continue
                report(m.group(1), m.start(), "%s(): one backend's own function, named outside backends/; "
                                              "ask hybpy::Backend instead" % m.group(1))
    return breaches


def check(native=NATIVE, third_party=THIRD_PARTY, exceptions=EXCEPTIONS):
    """(breaches, tolerated, stale): what fails, what an exception covers,
    and the exceptions that cover nothing."""
    breaches, tolerated, used = [], [], set()
    for rel, key, number, message in scan(native, third_party):
        entry = "native/%s:%d: %s" % (rel, number, message)
        if (rel, key) in exceptions:
            used.add((rel, key))
            tolerated.append(entry + "\n    tolerated: " + exceptions[(rel, key)])
        else:
            breaches.append(entry)
    stale = ["native/%s: the exception for %s matches nothing any more; delete it (it said: %s)"
             % (rel, key, why) for (rel, key), why in sorted(exceptions.items()) if (rel, key) not in used]
    return breaches, tolerated, stale


def main(argv):
    native = argv[1] if len(argv) > 1 else NATIVE
    breaches, tolerated, stale = check(native)
    for entry in tolerated:
        print("EXCEPTION  " + entry)
    for entry in breaches:
        print("BREACH     " + entry)
    for entry in stale:
        print("STALE      " + entry)
    if breaches or stale:
        print("layering check failed: %d breach(es), %d stale exception(s); the rule is in "
              "docs/architecture.md (Layers) and native/runtime/Backend.h" % (len(breaches), len(stale)))
        return 1
    print("layering holds: %d tolerated exception(s)" % len(tolerated))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
