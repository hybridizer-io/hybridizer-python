"""Compile a kernel from a module that is not the kernel's own.

Deliberately imports nothing the kernel uses -- no hybcuda, no threadIdx. A
transcoder that resolves the kernel's names against its caller's globals
instead of the kernel's __globals__ finds none of them here, emits an untyped
kernel, and NVRTC rejects it ("class uint3 has no member get_attribute").
That is what every helper library, decorator or Kernel class written in its
own file used to hit.
"""

import hybridcuda


def compile_kernel(func):
    hc = hybridcuda.processfunction(func)
    cuda = hc["cuda"]
    hc = hybridcuda.cudajitcode(hc)
    hc = hybridcuda.ptxlinkcode(hc)
    return hc, cuda
