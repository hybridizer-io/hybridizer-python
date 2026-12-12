# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Metal precision regression tests: processfunction(..., precision="single").

    PYTHONPATH=src python tests/gpu/metal_precision.py

Needs a usable Metal backend (Apple Silicon, macOS 15 or later), and runs by
hand: there is no Metal runner in CI. Elsewhere it says so and exits 0. What
the option does where it is not supported -- a PrecisionWarning, and double
precision -- needs no GPU, and tests/python/python_backend.py checks it.
"""

import math
import sys
import unittest
import warnings

import hybridizer as h
import numpy as np
from numpy.typing import NDArray


def increment(x):
    return x + 1.0


def calculate(out: NDArray[np.float32], x: float, y):
    out[0] = increment(x) - x
    out[1] = (y + 1.0) - y
    out[2] = (16777216.0 + out[2]) - 16777216.0
    out[3] = math.sqrt(6.25)


def sequence(values):
    values[0] = values[0] + 1.0
    values[1] = complex(2.5, 3.75)


def complex_parts(z: complex, out):
    out[0] = z.real
    out[1] = z.imag


def special_functions(x: float, y: float, out):
    out[0] = math.expm1(x)
    out[1] = math.log1p(x)
    out[2] = math.erf(x)
    out[3] = math.erfc(x)
    out[4] = math.gamma(y)
    out[5] = math.lgamma(y)
    out[6] = math.remainder(y, 2.0)
    out[7] = math.hypot(x, y)


def remainders_and_length(x: float, y: float, out):
    out[0] = math.fmod(x, y)
    out[1] = math.remainder(x, y)
    out[2] = math.hypot(x, y)


def typed64(data: NDArray[np.float64]):
    data[0] = 1.0


def shared64(data):
    buf = h.shared(np.float64, 1)
    buf[0] = 1.0
    data[0] = buf[0]


def run(kernel, *args):
    h.launch(kernel, 1, 1, 1, 1, 1, 1, 0, 0, *args)


class MetalPrecision(unittest.TestCase):
    def setUp(self):
        h.init("metal")

    def single(self, function):
        return h.compile(h.processfunction(function, precision="single"))

    def test_rounding_and_variant_lifetime(self):
        fun = h.processfunction(calculate, target="metal", precision="single")
        single = h.compile(fun)
        default = h.compile(h.processfunction(calculate))
        self.assertEqual(default["source"], h.processfunction(calculate, precision="double")["source"])
        self.assertNotEqual(single["source"], default["source"])
        for kernel, residual in ((single, 0), (default, 1), (single, 0)):
            out = np.ones(4, np.float32)
            run(kernel, out, 16777216., np.float32(16777216.))
            np.testing.assert_array_equal(out, [residual, residual, residual, 2.5])

    def test_scalar_and_sequence_layout(self):
        data = [16777216., 1 + 4j]
        run(self.single(sequence), data)
        self.assertEqual(data, [16777216., 2.5 + 3.75j])
        out = np.zeros(2, np.float32)
        run(self.single(complex_parts), 2.5 - 4.25j, out)
        np.testing.assert_array_equal(out, [2.5, -4.25])

    def test_math_rounding(self):
        kernel = self.single(special_functions)
        out = np.empty(8, np.float32)
        for x, y in ((2.0 ** -26, 3.0), (-0.75, -1.5), (1.25, 5.0)):
            run(kernel, x, y, out)
            expected = np.array([math.expm1(x), math.log1p(x), math.erf(x), math.erfc(x),
                                 math.gamma(y), math.lgamma(y), math.remainder(y, 2.0),
                                 math.hypot(x, y)], dtype=np.float32)
            np.testing.assert_array_max_ulp(out, expected, maxulp=4)

    def test_subnormal_math(self):
        tiny = float(np.finfo(np.float32).smallest_subnormal)
        kernel = self.single(remainders_and_length)
        out = np.empty(3, np.float32)
        for x, y in ((1.0, 3 * tiny), (-31 * tiny, 4 * tiny), (3 * tiny, 4 * tiny)):
            run(kernel, x, y, out)
            expected = np.array([math.fmod(x, y), math.remainder(x, y), math.hypot(x, y)],
                                dtype=np.float32)
            np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))

    def test_incompatible_arrays(self):
        kernel = self.single(sequence)
        doubles = np.ones(2, np.float64)
        for arg in (doubles, h.device_array(doubles), [doubles], (doubles,)):
            with self.assertRaisesRegex(RuntimeError, r"values.*float64"):
                run(kernel, arg)
        for function in (typed64, shared64):
            with self.assertRaisesRegex((ValueError, RuntimeError), "float64"):
                h.processfunction(function, precision="single")

    def test_single_elsewhere_warns_and_runs_double(self):
        for target in ("cuda", "hip"):
            with self.assertWarnsRegex(h.PrecisionWarning, "not supported yet on the %s backend" % target):
                kernel = h.processfunction(calculate, target=target, precision="single")
            self.assertEqual(kernel["source"], h.processfunction(calculate, target=target)["source"])
        with self.assertRaises(ValueError):
            h.processfunction(calculate, precision="half")
        kernel = self.single(calculate)
        h.init("python")
        try:
            with self.assertWarnsRegex(h.PrecisionWarning, "not supported yet on the python backend"):
                h.compile(kernel)
            out = np.ones(4, np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", h.PrecisionWarning)
                run(kernel, out, 16777216., np.float32(16777216.))
            # out[2] is left out: a float32 cell read on the host is a numpy
            # scalar, whose arithmetic is numpy's (float32 from numpy 2 on).
            np.testing.assert_array_equal(out[[0, 1, 3]], [1, 1, 2.5])
        finally:
            h.init("metal")
        self.assertEqual(kernel.get("precision"), "single")
        out = np.ones(4, np.float32)
        run(h.compile(kernel), out, 16777216., np.float32(16777216.))
        np.testing.assert_array_equal(out, [0, 0, 0, 2.5])


def metal_usable():
    """Why the Metal backend cannot run here, or None when it can."""
    for name, usable, detail in h.backends():
        if name == "metal":
            return None if usable else detail
    return "this build has no Metal backend"


if __name__ == "__main__":
    why = metal_usable()
    if why is not None:
        print("metal_precision.py: skipped, the Metal backend is not usable here: %s" % why)
        sys.exit(0)
    unittest.main()
