# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""What only the CUDA backend has.

    import hybridizer
    from hybridizer import cuda

    status = cuda.initcuda()          # a CUresult: 0 when a context is current
    hc = hybridizer.processfunction(kernel)
    hc = cuda.cudajitcode(hc)         # CUDA source -> PTX, hc["ptx"]
    hc = cuda.ptxlinkcode(hc)         # PTX -> cubin, hc["cubin"]

hybridizer.init() and hybridizer.compile() do the same on whichever backend
is there, and are what to write unless the PTX itself is what you are after.
"""

from ._hybridizer import cudajitcode, initcuda, ptxlinkcode

__all__ = ["cudajitcode", "initcuda", "ptxlinkcode"]
