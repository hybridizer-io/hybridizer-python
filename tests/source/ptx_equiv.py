# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""A fingerprint of the PTX NVRTC makes of every kernel, to compare two trees.

    python tests/source/ptx_equiv.py --out before.json      # in the tree before a change
    python tests/source/ptx_equiv.py --out after.json       # in the tree after it
    python tests/source/ptx_equiv.py --diff before.json after.json

golden_dump.py proves the generated CUDA source did not change. That is not
enough for a change to the runtime header, which every kernel is compiled
against: the source can be the same and the program different. This compiles
each kernel golden_dump.py knows with cudajitcode, and records a SHA-256 of
hc["ptx"] -- or of the NVRTC log, for a kernel NVRTC refuses, which is also
behaviour worth keeping.

The PTX itself is not committed: it depends on the toolkit and on the GPU's
architecture, so two fingerprint files only compare when they were made on the
same machine with the same toolkit. Needs a CUDA device (the target
architecture is read from it).
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import golden_dump  # noqa: E402
import hybridizer   # noqa: E402


def fingerprints():
    status = hybridizer.cuda.initcuda()
    if status != 0:
        raise SystemExit("initcuda returned %r; a CUDA device is needed" % status)
    found, _ = golden_dump.kernels()
    taken = {g: set() for g in golden_dump.GROUPS}
    out = {}
    for group, label, fn in found:
        key = "%s/%s" % (group, golden_dump.slug(label, taken[group]))
        try:
            hc = hybridizer.processfunction(fn)
        except Exception:  # noqa: BLE001 -- golden_dump records refusals
            continue
        try:
            hc = hybridizer.cuda.cudajitcode(hc)
            payload, kind = hc["ptx"], "ptx"
        except Exception as exc:  # noqa: BLE001
            payload, kind = golden_dump.normalise(str(exc), {}), "nvrtc-error"
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        out[key] = "%s %s" % (kind, hashlib.sha256(payload).hexdigest())
    return out


def diff(a_path, b_path):
    with open(a_path, encoding="utf-8") as f:
        a = json.load(f)
    with open(b_path, encoding="utf-8") as f:
        b = json.load(f)
    differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    for key in differ:
        print("  differs: %-60s %s -> %s" % (key, a.get(key, "(absent)")[:22],
                                             b.get(key, "(absent)")[:22]))
    print("%d of %d kernels compile to different PTX" % (len(differ), len(set(a) | set(b))))
    return 1 if differ else 0


def main(argv):
    if argv[:1] == ["--diff"] and len(argv) == 3:
        return diff(argv[1], argv[2])
    if argv[:1] == ["--out"] and len(argv) == 2:
        out = fingerprints()
        with open(argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
        ptx = sum(1 for v in out.values() if v.startswith("ptx "))
        print("%d kernels fingerprinted (%d PTX, %d NVRTC refusals) -> %s"
              % (len(out), ptx, len(out) - ptx, argv[1]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
