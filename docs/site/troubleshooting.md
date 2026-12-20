---
id: troubleshooting
title: Python Troubleshooting
sidebar_label: Troubleshooting
sidebar_position: 5
description: Common errors with Hybridizer Python on NVIDIA, AMD and Apple GPUs, and how to fix them.
keywords: [Hybridizer, Python, troubleshooting, errors, CUDA, HIP, Metal, doctor]
---

# Python Troubleshooting

Start with `python doctor.py` from the [samples](https://github.com/hybridizer-io/hybridizer-python/tree/main/samples): it checks the machine step by step — the backends it finds, the GPUs they see, a kernel run on the one chosen — stops at the first problem and prints the fix. Exit code 0 and a last line starting with `Ready.` mean the machine works.

When a kernel misbehaves, `print(hc["source"])` after `processfunction` shows the code generated for the GPU — usually the quickest way to understand an error.

## Common issues

| Symptom | Cause and fix |
|---|---|
| `no backend could be initialised` | No GPU runtime this machine can use; the message says why for each backend, as do `hybridizer.backends()` and `doctor.py`. Install the runtime for your GPU, or run on the CPU with `HYBRIDIZER_BACKEND=python` |
| A different GPU than the one you meant | `hybridizer.devices()` lists them in the order tried; set `HYBRIDIZER_BACKEND` and `HYBRIDIZER_DEVICE`, or call `hybridizer.init(backend, device=)` first |
| pip tries to *build* hybridizer, and fails | No wheel for your platform or Python. Use Windows x64, Linux x86_64 or macOS 15 arm64, with CPython 3.9 to 3.15; or install a C++ compiler |
| `hybridizer is not installed` | `pip install hybridizer-python` in the virtual environment you run from |
| `not implemented: ...` or `invalid argument: ...` from `processfunction` | A construct hybridizer cannot translate; the message names it. See [Writing Kernels](./writing-kernels) |
| `'threadIdx' is not a name this kernel can see` | An `import` placed inside a function. Import at the top of the module |
| `//` does not compile | An unannotated scalar: add `n: int` |

## NVIDIA (CUDA)

| Symptom | Cause and fix |
|---|---|
| `nvidia-smi` not found, or no GPU reported | No driver, or no GPU visible. Install the driver; in Docker add `--gpus all`; in WSL install the driver on Windows |
| `init` raises with `CUresult 100` | No CUDA device visible to this process; check `CUDA_VISIBLE_DEVICES` |
| `init` raises with `CUresult 999` or `3` | The driver needs a reboot after an update, or the GPU is in a bad state |
| `unsupported toolchain`, or error `222`, at `compile` | The driver is older than the NVRTC that compiled the kernel. Update the driver to R580 or newer |
| `compile` says NVRTC could not be loaded | Reinstall in the environment you run from (`pip install hybridizer-python` pulls `nvidia-cuda-nvrtc`) |
| `init` says the CUDA driver could not be loaded | `nvcuda.dll` / `libcuda.so.1` not found: install the NVIDIA driver |
| `launch: the kernel failed: CUDA_ERROR_LAUNCH_FAILED (CUresult 719)` | The kernel trapped on the GPU: a float index whose type was only known at run time, a value of the wrong type, or an out-of-bounds index in a kernel compiled with `boundscheck=False`. **Restart Python**: the context does not survive |

## AMD (HIP)

| Symptom | Cause and fix |
|---|---|
| `no AMD GPU is visible to this process` | Your user is not in the `video` and `render` groups, or a container was started without `--device /dev/kfd --device /dev/dri` |
| `print` fails at launch with `hipErrorIllegalState` | The GPU sits on a slot without PCIe atomics, which device printf needs. Remove the `print` |
| `hipErrorLaunchFailure` | Same causes as CUDA's launch failure; restart Python |

## Apple (Metal)

| Symptom | Cause and fix |
|---|---|
| `not an Apple Silicon GPU`, or Metal not found | The Metal backend needs Apple Silicon and macOS 15 or later |
| `TypeError: atomic_add on a 64-bit cell` | Apple GPUs have no 64-bit atomics: use a `float32` or `int32` array |
| `print` or recursion refused | Not available on Metal |
| `RuntimeError` from `launch` | Metal's equivalent of a trap; the device stays usable |
| Slow `float` arithmetic | Software double: consider `precision="single"` (see [Backends & Precision](./backends#metal-and-precision)) |
| `PrecisionWarning` | `precision="single"` on a backend that does not implement it: the kernel runs in double |

## Reporting an issue

Open an issue on [hybridizer-io/hybridizer-python](https://github.com/hybridizer-io/hybridizer-python/issues) with the output of `doctor.py`, `hybridizer.backends()`, and the kernel's `hc["source"]`.
