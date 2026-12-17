# Contributing

Bug reports, fixes, new language features and new samples are welcome. For a
change larger than a fix, open an issue first and say what you want to do:
the transcoder has more constraints than show in one file, and agreeing on
the approach first saves you rewriting the change.

## Reporting a bug

Say what you ran, what you expected and what happened, and include:

- the output of `python -c "import hybridizer; print(hybridizer.backends())"`
  and, if you have the samples, of `python samples/doctor.py`;
- the smallest kernel that shows the problem, with the arguments you launched
  it with;
- whether it also fails under `HYBRIDIZER_BACKEND=python`. If it does, the
  problem is in the algorithm or the threading; if it does not, it is in the
  generated code or the backend.

Report a vulnerability privately, not in an issue: see [SECURITY.md](SECURITY.md).

## Building

With a C++ compiler and a Python with its headers, from the root of the
repository:

```
python -m pip install setuptools numpy
python setup.py build_ext --inplace
```

The binary is built into `src/hybridizer`; put `src` on `PYTHONPATH` to import
the package from the checkout. No CUDA toolkit, ROCm or GPU is needed to build
(see [README.md](README.md#building)).

## Testing

A pull request runs, on Linux, macOS and Windows, everything that needs no
GPU (`.github/workflows/ci.yml`). Run the same before you push:

```
./tests/native/ast_roundtrip.sh python
python tests/source/golden_dump.py --check
PYTHONPATH=src HYBRIDIZER_BACKEND=python python tests/python/python_backend.py
PYTHONPATH=src HYBRIDIZER_BACKEND=python python tests/gpu/coverage.py
PYTHONPATH=src HYBRIDIZER_BACKEND=python python tests/gpu/gpu_endtoend.py
PYTHONPATH=src HYBRIDIZER_BACKEND=python python samples/run_all.py
PYTHONPATH=src HYBRIDIZER_BACKEND=python python tests/docs/docs_check.py
```

The tests that need a GPU run on the maintainers' machines, not on pull
requests: a self-hosted runner is never attached to a public repository. If
you have a GPU, run them too and say in the pull request which you ran, on
which GPU and backend:

```
python tests/verify.py                                   # NVIDIA
PYTHONPATH=src HYBRIDIZER_BACKEND=hip python tests/gpu/coverage.py   # AMD
python tests/source/metal_compile.py                     # macOS, Xcode
python samples/run_all.py                                # any GPU
```

[README.md](README.md#testing) lists what each test needs.

## Rules a change has to keep

- **The generated source is reviewed as a diff.** `tests/source/golden` holds
  the source generated for every kernel of the tests and samples, for CUDA,
  HIP and Metal. A change meant to alter it rewrites those files in the same
  commit (`python tests/source/golden_dump.py`); a change not meant to alter
  it leaves `--check` passing. Do not edit the files by hand.
- **A supported construct has a case that runs.** `tests/gpu/coverage.py` is
  the reference for what the language support is. A new construct comes with
  a case there; a construct that stops being supported has its case marked
  so, with the message the user now gets.
- **Refuse by name rather than crash on the device.** What a backend cannot
  run is refused when the kernel is transcoded or launched, with a message
  that names the construct or the argument.
- **Every backend, or a refusal.** A feature added for one backend either
  works on the others or is refused there by name. The python backend
  follows what a device does; [docs/architecture.md](docs/architecture.md#the-python-backend)
  lists where it differs.
- **No build-time dependency on a GPU toolkit.** The extension loads CUDA,
  NVRTC and HIP at run time, so that one wheel serves every machine.
- **User-visible changes go in [CHANGELOG.md](CHANGELOG.md)**, under
  *Unreleased*.

## Documentation

The user documentation is in [docs/site](docs/site), one Markdown page per
topic, and is published on
[docs.hybridizer.io/python](https://docs.hybridizer.io/python/overview) as it
is at the newest release tag: what the site shows is what PyPI installs. A
change that users see updates its page in the same pull request; it goes
online with the next release, not before.

- Keep each page's front matter: `id` is the file name (it makes the URL),
  `sidebar_position` its place in the menu.
- Link to another page of docs/site as `./backends#metal-and-precision`, to a
  page of the C# documentation as `/platforms/metal`.
- A python block that imports hybridizer and elides nothing (`...`) is run as
  a program by `tests/docs/docs_check.py`, under the python backend: keep
  such examples complete, or elide on purpose.

`docs/architecture.md` is for contributors and is not published.

## Style

No formatter is enforced. Follow the code around the change: tabs in the C++
of `native/`, PEP 8 in the Python. The runtime headers in
`src/hybridizer/include` keep their line endings (`.gitattributes`); do not
let an editor convert them.

## How a pull request is merged

A pull request is squash merged: its commits become one commit on `main`,
whose subject is the pull request's title and whose body is its description.
You need not tidy the history of your branch -- fix-ups and merges from
`main` are fine -- but write the title and the description as that commit's
message. The title is a sentence saying what the change does for its user, in
the imperative ("Keep an array on the device across launches, so a kernel run
many times stops paying for its transfers"), and the description says why.

One logical change per pull request: two unrelated changes go in two pull
requests. A pull request needs the CI checks green before it can be merged.

## License

The project is under the [MIT license](LICENSE). By opening a pull request you
agree that your contribution is released under the same license.
