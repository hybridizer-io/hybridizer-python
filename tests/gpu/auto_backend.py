# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The backend and the device chosen without being asked for.

    python tests/gpu/auto_backend.py

Each scenario runs in a fresh interpreter, because what it checks is what a
process does before anything has picked a backend:

- no init at all: processfunction, compile and launch pick the backend
  init() would have picked, and the kernel runs;
- a kernel transcoded for another target is transcoded again by compile, for
  the backend in use, and runs; one that cannot be (no function to transcode
  from) is still refused, by name;
- devices() lists every GPU the usable backends see, in the order init()
  tries them, and marks the one in use; init(device=...) and
  HYBRIDIZER_DEVICE choose one, and a device that is not there is refused
  with how many there are;
- the python backend is listed as usable, and chosen only when it is named.

Needs a GPU. Exit code: the number of scenarios that failed.

With HYBRIDIZER_BACKEND=python every scenario runs under the python backend,
where two things differ by design: a kernel is transcoded for CUDA (the
backend runs the function, and transcodes only to refuse what a GPU would),
and it is never transcoded again for the backend in use.
"""

import os
import subprocess
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")

PRELUDE = textwrap.dedent("""
    import os, sys, numpy
    sys.path.insert(0, %r)
    import hybridizer
    from hybridizer import threadIdx

    def fill(n: int, out):
        i = threadIdx.x
        if i < n:
            out[i] = 2.0 * i

    def ran(hc):
        out = numpy.zeros(8)
        hybridizer.launch(hc, 1, 1, 1, 8, 1, 1, 0, 0, 8, out)
        assert list(out) == [2.0 * i for i in range(8)], out

    # The target a backend's kernels are written for: its own, except the
    # python backend's, which are written for CUDA.
    def written_for(backend):
        return "cuda" if backend == "python" else backend
""" % ROOT)

SCENARIOS = [
    ("no init: processfunction, compile and launch pick a backend", """
        hc = hybridizer.processfunction(fill)
        usable = [b[0] for b in hybridizer.backends() if b[1]]
        expected = os.environ.get("HYBRIDIZER_BACKEND") or usable[0]
        assert hc["target"] == written_for(expected), (hc["target"], expected, usable)
        ran(hybridizer.compile(hc))
        print(hc["target"])
    """),
    ("no init: launch alone compiles nothing, and says so", """
        hc = hybridizer.processfunction(fill)
        try:
            ran(hc)
        except RuntimeError as e:
            assert "has not been linked" in str(e), e
        else:
            raise AssertionError("a kernel that was never compiled launched")
        print("refused")
    """),
    ("a kernel transcoded for another target is transcoded again", """
        active = hybridizer.init()
        other = [n for n in ("cuda", "hip", "metal") if n != written_for(active)][0]
        hc = hybridizer.processfunction(fill, target=other)
        assert hc["target"] == other
        hybridizer.compile(hc)
        # The python backend runs the function, and leaves the source alone.
        assert hc["target"] == (other if active == "python" else active), hc["target"]
        ran(hc)
        print("%s -> %s" % (other, hc["target"]))
    """),
    ("a compiled kernel launched under another target is rebuilt", """
        active = hybridizer.init()
        other = [n for n in ("cuda", "hip", "metal") if n != written_for(active)][0]
        hc = hybridizer.processfunction(fill, target=other)
        hc["binary"] = b"not an image for this backend"
        ran(hc)
        assert hc["target"] == (other if active == "python" else active), hc["target"]
        print("rebuilt" if active != "python" else "ran as it is")
    """),
    ("a kernel with no function to transcode from is still refused", """
        active = hybridizer.init()
        other = [n for n in ("cuda", "hip", "metal") if n != written_for(active)][0]
        hc = hybridizer.processfunction(fill, target=other)
        hc.pop("function", None)
        try:
            hybridizer.compile(hc)
        except ValueError as e:
            assert "transcoded for " + other in str(e), e
        else:
            raise AssertionError("compiled a kernel written for another target")
        print("refused")
    """),
    ("devices(): every GPU, in the order init() tries them", """
        listed = hybridizer.devices()
        assert listed, "no device listed on a machine with a GPU"
        for d in listed:
            backend, index, name, memory, arch, active = d
            assert isinstance(index, int) and index >= 0 and name and memory > 0, d
            assert not active, d
        chosen = hybridizer.init()
        listed = hybridizer.devices()
        actives = [d for d in listed if d[5]]
        assert len(actives) == 1 and actives[0][0] == chosen, listed
        assert actives[0] == listed[0] or listed[0][0] != chosen, listed
        print("; ".join("%s:%d %s %.1f GB%s" % (d[0], d[1], d[2], d[3] / 2**30,
                                                   " (in use)" if d[5] else "") for d in listed))
    """),
    ("init(device=0) and HYBRIDIZER_DEVICE=0 choose the first device", """
        b = hybridizer.init(device=0)
        assert [d for d in hybridizer.devices() if d[5]][0][:2] == (b, 0)
        os.environ["HYBRIDIZER_DEVICE"] = "0"
        assert hybridizer.init() == b
        ran(hybridizer.compile(hybridizer.processfunction(fill)))
        print(b)
    """),
    ("a device that is not there is refused, with how many there are", """
        backend = hybridizer.devices()[0][0]
        try:
            hybridizer.init(backend, device=99)
        except RuntimeError as e:
            assert "99" in str(e) and "device" in str(e), e
        else:
            raise AssertionError("init accepted device 99")
        os.environ["HYBRIDIZER_DEVICE"] = "99"
        try:
            hybridizer.compile(hybridizer.processfunction(fill))
        except RuntimeError as e:
            assert "99" in str(e), e
        else:
            raise AssertionError("HYBRIDIZER_DEVICE=99 was not refused")
        print("refused")
    """),
    ("CUDA and HIP: switch a compiled kernel between GPUs", """
        usable = [name for name, ok, _ in hybridizer.backends() if ok]
        if os.environ.get("HYBRIDIZER_BACKEND") == "python" or not {"cuda", "hip"} <= set(usable):
            print("needs both CUDA and HIP, skipped")
        else:
            assert usable.index("cuda") < usable.index("hip"), usable
            hc = None
            for name in ("cuda", "hip", "cuda"):
                assert hybridizer.init(name) == name
                if hc is None:
                    hc = hybridizer.compile(hybridizer.processfunction(fill))
                ran(hc)
                assert hc["target"] == name, hc["target"]
                assert [d[0] for d in hybridizer.devices() if d[5]] == [name]
            print("cuda -> hip -> cuda")
    """),
    ("python: listed as usable, chosen only when named", """
        listed = hybridizer.backends()
        assert listed[-1][0] == "python" and listed[-1][1] and listed[-1][2], listed
        named = os.environ.get("HYBRIDIZER_BACKEND") == "python"
        chosen = hybridizer.init()
        assert (chosen == "python") == named, chosen
        assert hybridizer.init("python") == "python"
        assert [d[0] for d in hybridizer.devices() if d[5]] == ["python"]
        ran(hybridizer.compile(hybridizer.processfunction(fill)))
        assert hybridizer.init(chosen) == chosen
        print("init() chose %s" % chosen)
    """),
]


def main():
    failed = 0
    for label, body in SCENARIOS:
        env = dict(os.environ)
        env.pop("HYBRIDIZER_DEVICE", None)
        # A file and not python -c: processfunction reads the kernel's source.
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "scenario.py")
            with open(script, "w") as f:
                f.write(PRELUDE + textwrap.dedent(body))
            proc = subprocess.run([sys.executable, script], cwd=tmp, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = proc.stdout.decode("utf-8", "replace").strip().splitlines()
        if proc.returncode == 0:
            print("  ok    %-64s %s" % (label, out[-1] if out else ""))
        else:
            failed += 1
            print("  FAIL  %s" % label)
            print("\n".join("        " + l for l in out[-6:]))
    print()
    print("%d of %d scenarios pass" % (len(SCENARIOS) - failed, len(SCENARIOS)))
    return failed


if __name__ == "__main__":
    sys.exit(main())
