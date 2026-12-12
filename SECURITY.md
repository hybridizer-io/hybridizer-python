# Security policy

## Reporting a vulnerability

Report it privately, through GitHub: on this repository's **Security** tab,
**Report a vulnerability**. Do not open a public issue or pull request for it.

Say what an attacker controls, what they gain, and how to reproduce it: the
version of `hybridizer-python`, the system, the backend, and the smallest
script that shows it. We will acknowledge the report, keep you informed while
we work on it, and credit you in the advisory unless you ask us not to.

## Supported versions

Fixes go into the latest release only.

## What is in scope

`hybridizer.processfunction`, `compile` and `launch` run the kernel they are
given, on the GPU or, under the python backend, in the interpreter: running
an untrusted kernel is running untrusted code, as with any Python function.
That is by design and not a vulnerability.

In scope, for example:

- `launch` or `device_array` reading or writing host memory outside the
  arrays it was given, from arguments a caller controls (a shape, a stride, a
  dtype, a list);
- the extension loading a library (the NVIDIA driver, NVRTC, the HIP
  runtime) from a location an attacker can write to, such as the current
  directory;
- the build and release workflows letting someone else's code into a
  published wheel or sdist.
