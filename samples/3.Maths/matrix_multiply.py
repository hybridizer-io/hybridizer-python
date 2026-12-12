# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Multiply two square matrices with shared-memory tiling: C = A @ B.

Each 16x16 block of threads computes a 16x16 tile of C. It walks along the
shared dimension one tile at a time, loading a tile of A and a tile of B into
shared memory so that every element read from global memory is reused 16
times. Shared arrays are one-dimensional here, indexed row * TILE + column.
"""

import os
import sys

import numpy
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import Kernel, report, show_source, size  # noqa: E402

from hybridizer import blockDim, blockIdx, shared, syncthreads, threadIdx  # noqa: E402

TILE = 16


def matmul(n: int, a: NDArray[numpy.float64], b: NDArray[numpy.float64],
           c: NDArray[numpy.float64]):
    # `n: int` makes n a plain C++ int. Unannotated, a scalar parameter is a
    # boxed Python value, and integer division on it (n + TILE - 1) // TILE
    # has no device implementation.
    #
    # The arrays are annotated with their element type for speed: a[row, k]
    # is then a load of a double, where an unannotated array is asked for its
    # dtype on every read. The kernel works without the annotations too.
    ta = shared(numpy.float64, 256)  # TILE * TILE
    tb = shared(numpy.float64, 256)
    tx = threadIdx.x
    ty = threadIdx.y
    row = blockIdx.y * blockDim.y + ty
    col = blockIdx.x * blockDim.x + tx

    acc = 0.0
    for t in range((n + TILE - 1) // TILE):
        # Load one tile of each operand, padding with zeros past the edge.
        k = t * TILE + tx
        if row < n and k < n:
            ta[ty * TILE + tx] = a[row, k]
        else:
            ta[ty * TILE + tx] = 0.0
        k = t * TILE + ty
        if k < n and col < n:
            tb[ty * TILE + tx] = b[k, col]
        else:
            tb[ty * TILE + tx] = 0.0
        syncthreads()

        for i in range(TILE):
            acc += ta[ty * TILE + i] * tb[i * TILE + tx]
        syncthreads()

    if row < n and col < n:
        c[row, col] = acc


def main():
    # Not a multiple of TILE on purpose: the edge tiles are padded. 200 under
    # the python backend, which takes seven seconds for it, and would take
    # a quarter of an hour for 1000.
    n = size(1000, python=200)
    rng = numpy.random.default_rng(5)
    a = rng.random((n, n))
    b = rng.random((n, n))
    c = numpy.zeros((n, n))

    blocks = (n + TILE - 1) // TILE
    k = Kernel(matmul)
    seconds = k.launch(grid=(blocks, blocks), block=(TILE, TILE), args=(n, a, b, c))

    err = float(numpy.max(numpy.abs(c - a @ b)))
    gflops = 2.0 * n ** 3 / seconds / 1e9
    report("matrix_multiply", err < 1e-9, "%dx%d, max |err| %.2g, %.1f ms (%.0f GFLOP/s fp64 incl. transfers)"
           % (n, n, err, seconds * 1e3, gflops))
    show_source(k)


if __name__ == "__main__":
    main()
