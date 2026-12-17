# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""PYTHONPATH=src python tests/python/parallel.py (no GPU required)."""

import inspect
import os
import unittest
from unittest.mock import patch

import numpy
from numpy.typing import NDArray

import hybridizer
from hybridizer import In, Out, parallel, prange
from hybridizer import prange as marked
from hybridizer import syncthreads as sync
from hybridizer._triangle import Triangle

OTHER = 3


def wait_for_block():
    sync()


def scale(n: int, inputs: In[NDArray[numpy.float64]], arrays: Out[NDArray[numpy.float64]],
          /, *, factor: float = 2.0):
    """Double the values unless given a different factor."""
    for i in range(n):
        arrays[i] = inputs[i] * factor


@parallel(collapse=2, threads=2, blocks=2)
def paint(width: int, height: int, grid):
    for row in range(height):
        for col in range(width):
            grid[row, col] = grid[row, col] + 1 + row * width + col


class ParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = hybridizer.init(os.environ.get("HYBRIDIZER_BACKEND") or "python")

    def test_prange_host_work_and_local_array(self):
        @parallel(threads=4, blocks=1)
        def transform(src: In[NDArray[numpy.float64]], log, /, *, factor=2.0) -> numpy.ndarray:
            log.append("before")
            count = len(src)
            scale: float = factor + 1.0
            result: Out[NDArray[numpy.float64]] = numpy.empty(count)
            for i in prange(count):
                result[i] = scale * src[i]
            log.append(float(result.sum()))
            return result

        for target in ("cuda", "hip", "metal"):
            kernel = hybridizer.processfunction(transform.lowered, target=target)
            self.assertEqual(kernel["argdirections"], ["in", "inout", "inout", "out"])
        self.assertNotIn("log", inspect.signature(transform.lowered).parameters)
        self.assertIs(inspect.signature(transform).return_annotation, numpy.ndarray)
        self.assertIs(inspect.signature(transform.lowered).return_annotation, inspect.Signature.empty)
        self.assertNotIn("append", inspect.getsource(transform.lowered))
        self.assertIn("transform", transform.prepare().source)
        src = numpy.arange(31, dtype=numpy.float64)
        log, reference = [], []
        actual = transform.with_options(arrays="copy")(src, log, factor=3.0)
        expected = transform.__wrapped__(src, reference, factor=3.0)
        numpy.testing.assert_array_equal(actual, expected)
        self.assertEqual(log, reference)
        self.assertEqual(log, ["before", float(expected.sum())])

    def test_prange_device_array_and_definition_expressions(self):
        events = []

        def once(name, value):
            events.append(name)
            return value

        @parallel
        def fill(n, out: Out[NDArray[numpy.float64]], log: once("annotation", list),
                 value: float = once("default", 3.0)):
            for i in prange(n):
                out[i] = value
            log.append("after")
            return out

        target = hybridizer.device_empty((7,))
        try:
            self.assertIs(fill(7, target, events), target)
            numpy.testing.assert_array_equal(target.to_host(), numpy.full(7, 3.0))
            self.assertCountEqual(events, ["annotation", "default", "after"])
        finally:
            target.free()

    def test_prange_empty_and_early_return(self):
        @parallel
        def maybe(n, events, out):
            events.append("before")
            if n is None:
                return "early"
            for i in prange(n):
                out[i] = 2.0
            events.append("after")
            return len(events)

        with patch.object(hybridizer, "processfunction") as transcode, patch.object(hybridizer, "launch") as launch:
            for n in (0, -1):
                events = []
                self.assertEqual(maybe(n, events, None), 2)
                self.assertEqual(events, ["before", "after"])
            self.assertEqual(maybe(None, [], None), "early")
            transcode.assert_not_called()
            launch.assert_not_called()

    def test_only_the_marked_loop_runs_on_device(self):
        @parallel
        def rows(n, cols, out, totals):
            for row in range(n):
                offset = 10.0 * row
                for col in hybridizer.prange(cols):
                    value = offset
                    for k in range(col):
                        value += k
                    out[row, col] = value
                totals.append(float(out[row].sum()))
            return totals

        expected = numpy.empty((3, 7))
        actual = numpy.empty_like(expected)
        totals = rows.__wrapped__(*expected.shape, expected, [])
        with patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch, \
                patch.object(hybridizer, "compile", wraps=hybridizer.compile) as compile_kernel:
            self.assertEqual(rows(*actual.shape, actual, []), totals)
            self.assertEqual(launch.call_count, 3)
            self.assertEqual(compile_kernel.call_count, 1)
        numpy.testing.assert_array_equal(actual, expected)

    def test_prange_start_stop_step(self):
        @parallel(threads=2, blocks=2)
        def subset(first, last, step, record, parallel_range):
            for i in marked(record(first), record(last), record(step)):
                parallel_range[i] = i * 2.0

        @parallel
        def interior(a):
            for i in prange(1, len(a) - 1):
                a[i] = a[i] + 1.0

        for args in ((2, 30, 3), (30, 0, -2), (3, 5, -1), (12, 4, 1)):
            self.assertEqual(prange(*args), range(*args))
            events = []

            def record(value, events=events):
                events.append(value)
                return value

            actual = numpy.zeros(31)
            expected = numpy.zeros_like(actual)
            for i in range(*args):
                expected[i] = 2.0 * i
            subset(*args, record, actual)
            self.assertEqual(events, list(args))
            numpy.testing.assert_array_equal(actual, expected)
        with self.assertRaises(ValueError):
            subset(0, 3, 0, int, None)
        out = numpy.zeros(7)
        interior(out)
        numpy.testing.assert_array_equal(out, [0, 1, 1, 1, 1, 1, 0])

    def test_prange_signed_limits(self):
        @parallel
        def extreme(first, last, step, result):
            for i in prange(first, last, step):
                result[0] = i

        result = numpy.zeros(1, dtype=numpy.float64)
        for start in (-2**31, 2**31 - 1):
            extreme(start, start + 1, 1, result)
            self.assertEqual(result[0], start)
        with patch.object(hybridizer, "launch") as launch:
            for args in ((2**31, 2**31 + 1, 1), (-2**31 - 1, 0, 3), (0, 1, 2**31),
                         (0, -1, -2**31 - 1), (0, 2**80, 1)):
                with self.subTest(args=args), self.assertRaisesRegex(ValueError, "32-bit"):
                    extreme(*args, result)
            launch.assert_not_called()

    def test_prange_failure_skips_host_suffix(self):
        @parallel
        def checked(n, out, log):
            log.append("first")
            for i in prange(n):
                out[i] = 2.0
            log.append("last")

        log = []
        with self.assertRaises(IndexError):
            checked(3, numpy.empty(2), log)
        self.assertEqual(log, ["first"])

    def test_local_array_can_share_an_import_alias(self):
        @parallel
        def fill(n, marked):
            for i in range(n):
                marked[i] = 3.0

        values = numpy.zeros(4)
        fill(len(values), values)
        numpy.testing.assert_array_equal(values, numpy.full(4, 3.0))

    def test_prange_stages_share_arrays_and_host_results(self):
        @parallel(threads=4, blocks=2)
        def differences(src: In[NDArray[numpy.float64]], log, /, *, factor: float = 2.0):
            n = len(src)
            scratch: NDArray[numpy.float64] = numpy.empty(n)
            for i in prange(n):
                value = factor * src[i]
                scratch[i] = value * value
            log.append(float(scratch.sum()))
            offset: float = log[-1]
            result: Out[NDArray[numpy.float64]] = numpy.empty(n - 1)
            for i in hybridizer.prange(n - 1, 0, -1):
                value = scratch[i] - scratch[i - 1]
                result[i - 1] = offset + value
            return result

        x = numpy.arange(31, dtype=numpy.float64)
        reference = []
        expected = differences.__wrapped__(x, reference)
        with patch.object(hybridizer, "compile", wraps=hybridizer.compile) as compile_kernel:
            first, second = differences.lowered
            self.assertNotEqual(first.__name__, second.__name__)
            self.assertNotIn("result", inspect.signature(first).parameters)
            self.assertNotIn("src", inspect.signature(second).parameters)
            for target in ("cuda", "hip", "metal"):
                self.assertIn("in", hybridizer.processfunction(first, target=target)["argdirections"])
                self.assertIn("out", hybridizer.processfunction(second, target=target)["argdirections"])
            compile_kernel.assert_not_called()
            self.assertIs(differences.prepare(), differences)
            self.assertEqual(compile_kernel.call_count, 2)
            source = differences.source
            self.assertLess(source.index(first.__name__), source.index(second.__name__))
            for run in (differences, differences.with_options(arrays="copy")):
                log = []
                numpy.testing.assert_array_equal(run(x, log), expected)
                self.assertEqual(log, reference)
            self.assertEqual(compile_kernel.call_count, 2)

    def test_prange_compiles_only_reached_nonempty_loops(self):
        @parallel
        def update(n, a, repeat):
            if repeat:
                for j in range(repeat):
                    for i in marked(n):
                        a[i] = a[i] + j + 1
            for i in prange(0, n, 2):
                a[i] = a[i] * 2.0
            if n < 3:
                return
            for i in prange(1, n, 2):
                a[i] = a[i] - 1.0

        with patch.object(hybridizer, "compile", wraps=hybridizer.compile) as compile_kernel, \
                patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch:
            update(0, None, 2)
            compile_kernel.assert_not_called()
            launch.assert_not_called()
            values = numpy.ones(17)
            update(1, values, 0)
            self.assertEqual(compile_kernel.call_count, 1)
            self.assertEqual(launch.call_count, 1)
            expected = values.copy()
            update.__wrapped__(17, expected, 3)
            update.with_options(arrays="copy")(17, values, 3)
            numpy.testing.assert_array_equal(values, expected)
            self.assertEqual(compile_kernel.call_count, 3)
            self.assertEqual(launch.call_count, 6)

    def test_prange_device_dependency_and_failure(self):
        @parallel
        def reverse(n, scratch, out, events):
            for i in prange(n):
                scratch[i] = i * 2.0
            events.append("filled")
            for i in prange(n):
                out[i] = scratch[n - i - 1]
            events.append("reversed")
            for i in prange(n):
                scratch[i] = -1.0

        scratch = hybridizer.device_empty((33,))
        try:
            events = []
            with self.assertRaises(IndexError):
                reverse(33, scratch, numpy.empty(32), events)
            self.assertEqual(events, ["filled"])
            numpy.testing.assert_array_equal(scratch.to_host(), 2.0 * numpy.arange(33))
            out = numpy.empty(33)
            reverse(33, scratch, out, events)
            numpy.testing.assert_array_equal(out, 2.0 * numpy.arange(32, -1, -1))
            numpy.testing.assert_array_equal(scratch.to_host(), -1.0)
        finally:
            scratch.free()

    def test_nested_prange_uses_one_grid_and_preserves_steps(self):
        @parallel(threads=2, blocks=2)
        def update(h: int, w: int, a: NDArray[numpy.float64]):
            for row in marked(h - 1, -1, -2):
                for col in hybridizer.prange(1, w, 3):
                    a[row, col] = a[row, col] + row * w + col
            return float(a.sum())

        self.assertTrue(callable(update.lowered))
        with patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch, \
                patch.object(hybridizer, "compile", wraps=hybridizer.compile) as compile_kernel:
            for width, grid_x in ((6, 1), (29, 2)):
                actual = numpy.ones((13, width))
                expected = actual.copy()
                total = update.__wrapped__(*expected.shape, expected)
                self.assertEqual(update.with_options(arrays="copy")(*actual.shape, actual), total)
                numpy.testing.assert_array_equal(actual, expected)
                self.assertEqual(launch.call_args.args[1:9], (grid_x, 2, 1, 2, 2, 1, 0, 0))
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(compile_kernel.call_count, 1)

    def test_prange_mixed_dimensions(self):
        @parallel
        def expand(n: int, depth: int, line, plane, volume):
            for x in prange(n):
                line[x] = x + 1.0
            for y in prange(n):
                for x in prange(n):
                    plane[y, x] = line[x] + y * n
            for z in prange(depth):
                for y in prange(n):
                    for x in prange(n):
                        volume[z, y, x] = plane[y, x] + z * n * n
            return volume

        n, depth = 17, 9
        args = (n, depth, numpy.empty(n), numpy.empty((n, n)), numpy.empty((depth, n, n)))
        self.assertEqual(len(expand.lowered), 3)
        with patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch:
            result = expand(*args)
            self.assertEqual([call.args[1:7] for call in launch.call_args_list],
                             [(1, 1, 1, 128, 1, 1), (2, 2, 1, 16, 16, 1), (3, 3, 2, 8, 8, 8)])
        numpy.testing.assert_array_equal(result, numpy.arange(1, result.size + 1).reshape(result.shape))

    def test_nested_prange_range_evaluation(self):
        @parallel(threads=2, blocks=1)
        def fill(bound, out):
            for z in prange(bound(0)):
                for y in prange(bound(1)):
                    for x in prange(bound(2)):
                        out[z, y, x] = z * 100.0 + y * 10 + x
            return "after"

        calls = []

        def bound(axis):
            calls.append(axis)
            return shape[axis]

        with patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch:
            for shape in ((0,), (2, 0), (2, 2, 0)):
                calls.clear()
                self.assertEqual(fill(bound, None), "after")
                self.assertEqual(calls, list(range(len(shape))))
            shape = (1, 2**31, 1)
            with self.assertRaisesRegex(ValueError, "32-bit"):
                fill(bound, None)
            launch.assert_not_called()
            shape = (5, 7, 9)
            calls.clear()
            volume = numpy.empty(shape)
            fill(bound, volume)
            self.assertEqual(calls, [0, 1, 2])
            self.assertEqual(launch.call_count, 1)
            z, y, x = numpy.indices(shape)
            numpy.testing.assert_array_equal(volume, z * 100 + y * 10 + x)

    def test_prange_triangle_and_diagonal(self):
        @parallel(threads=2, blocks=2)
        def fill(n: int, a: NDArray[numpy.float64]):
            for i in prange(n):
                for j in marked(i + 1):
                    a[i, j] = a[i, j] + 1.0
            for i in prange(n):
                for j in hybridizer.prange(i + 1, n):
                    a[i, j] = a[i, j] + 2.0
            return a

        with patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch, \
                patch.object(hybridizer, "compile", wraps=hybridizer.compile) as compile_kernel:
            for n in (1, 17, 33):
                a = numpy.zeros((n, n))
                result = fill.with_options(arrays="copy")(n, a)
                expected = 1.0 + numpy.triu(numpy.ones_like(a), 1)
                numpy.testing.assert_array_equal(result, expected)
            # The strict upper triangle is empty for n == 1.
            self.assertEqual(launch.call_count, 5)
            self.assertEqual(compile_kernel.call_count, 2)
            # One axis of exactly n * (n - 1) / 2 points, the last argument,
            # with as many blocks as two axes of blocks=2 would have.
            self.assertEqual(launch.call_args.args[1:7], (4, 1, 1, 2, 1, 1))
            self.assertEqual(launch.call_args.args[-1], 33 * 32 // 2)

    def test_prange_triangle_launches_only_its_points(self):
        @parallel(threads=3, blocks=2)
        def fill(start: int, stop: int, step: int, offset: int, a):
            for i in prange(start, stop, step):
                for j in prange(offset - 2 * i, 3 * i - offset, -1):
                    a[i, j + 40] = a[i, j + 40] + 1.0 + i * 100 + j

        # Descending rows, an inner step of -1 and rows empty at one end.
        rng = numpy.random.default_rng(7)
        for _ in range(40):
            start, stop = (int(v) for v in rng.integers(0, 14, 2))
            step = int(rng.choice([-3, -2, -1, 1, 2, 3]))
            offset = int(rng.integers(-6, 7))
            a = numpy.zeros((14, 100))
            expected = a.copy()
            fill.__wrapped__(start, stop, step, offset, expected)
            with patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch:
                fill(start, stop, step, offset, a)
            numpy.testing.assert_array_equal(a, expected)
            points = int(numpy.count_nonzero(expected))
            self.assertEqual(launch.call_count, int(points > 0))
            if points:
                self.assertEqual(launch.call_args.args[-1], points)

    def test_prange_triangle_row_blocks(self):
        @parallel(threads=4, blocks=2)
        def fill(n: int, a):
            for i in prange(n):
                for j in prange(i, n):
                    a[i, j] = a[i, j] + 1.0 + i * n + j

        # Past the 32-bit limit, consecutive blocks of whole rows, each with
        # rows times its longest row within the limit.
        n = 9
        a = numpy.zeros((n, n))
        expected = a.copy()
        fill.__wrapped__(n, expected)
        with patch.object(hybridizer._parallel, "_INT_MAX", 10), \
                patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch:
            fill(n, a)
        numpy.testing.assert_array_equal(a, expected)
        counts = [call.args[-1] for call in launch.call_args_list]
        self.assertEqual(sum(counts), n * (n + 1) // 2)
        self.assertEqual(counts, [9, 8, 7, 6, 9, 6])

        # 5 billion points, sized on the host only: four row blocks.
        n = 100_000
        triangle = Triangle((range(n),), lambda i: (0, i + 1), (), 1)
        blocks = list(triangle.chunks(2**31 - 1))
        self.assertEqual(sum(len(block.range) for block in blocks), n * (n + 1) // 2)
        self.assertTrue(all(len(block.range) <= 2**31 - 1 for block in blocks))
        self.assertEqual([(block.first_row, block.first_length) for block in blocks],
                         [(0, 1), (46340, 46341), (74980, 74981), (97096, 97097)])
        self.assertEqual(blocks[-1].first_row + blocks[-1].rows, n)

    def test_prange_triangle_steps_and_empty_rows(self):
        @parallel(threads=2, blocks=1)
        def wedge(n: int, step: int, a):
            for i in prange(n - 1, -1, -2):
                for j in prange(i, n - i, step):
                    a[i, j] = a[i, j] + 1.0 + i * n + j

        for n in (2, 7, 18, 31):
            for step in (1, 3, -1, -2):
                actual = numpy.full((n, n), -1.0)
                expected = actual.copy()
                wedge.__wrapped__(n, step, expected)
                wedge(n, step, actual)
                numpy.testing.assert_array_equal(actual, expected)
        with self.assertRaises(ValueError):
            wedge(7, 0, None)

    def test_prange_triangle_3d(self):
        @parallel(threads=2, blocks=2)
        def triples(n, out):
            for i in prange(n):
                for j in prange(i + 1):
                    for k in prange(j, i + 1, 2):
                        out[i, j, k] = out[i, j, k] + 1.0

        n = 13
        expected = numpy.zeros((n, n, n))
        triples.__wrapped__(n, expected)
        out = hybridizer.device_array(numpy.zeros_like(expected))
        try:
            with patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch:
                triples(n, out)
                self.assertEqual(launch.call_count, 1)
                self.assertEqual(launch.call_args.args[1:7], (2, 2, 2, 2, 2, 2))
            numpy.testing.assert_array_equal(out.to_host(), expected)
        finally:
            out.free()

    def test_prange_triangle_empty(self):
        @parallel
        def strict(n, a, events):
            events.append("before")
            for i in prange(n):
                for j in prange(i):
                    a[i, j] = 1.0
            events.append("after")

        with patch.object(hybridizer, "compile") as compile_kernel, patch.object(hybridizer, "launch") as launch:
            for n in (-4, 0, 1):
                events = []
                strict(n, None, events)
                self.assertEqual(events, ["before", "after"])
            compile_kernel.assert_not_called()
            launch.assert_not_called()

    def test_prange_triangle_host_expressions(self):
        @parallel(threads=2, blocks=1)
        def shifted(a, stop, offset: int):
            for i in prange(1, len(a), 2):
                for j in prange(2 * i + offset, stop()):
                    a[i, j] = j - i

        calls = []

        def stop():
            calls.append("stop")
            return 23

        shifted(numpy.empty((0, 23)), stop, -1)
        self.assertEqual(calls, [])
        a = numpy.full((15, 23), -1.0)
        expected = a.copy()
        shifted.__wrapped__(expected, lambda: 23, -1)
        shifted(a, stop, -1)
        self.assertEqual(calls, ["stop"])
        numpy.testing.assert_array_equal(a, expected)

    def test_prange_triangle_limits(self):
        @parallel
        def shifted(n, base, out):
            for i in prange(n):
                for j in prange(base + i, base + i + 1):
                    out[i] = j

        @parallel
        def wide(n, scale, out):
            for i in prange(n):
                for j in prange(scale * i * scale):
                    out[i, j] = 1.0

        out = numpy.empty(2)
        shifted(2, 2**31 - 2, out)
        numpy.testing.assert_array_equal(out, [2**31 - 2, 2**31 - 1])
        with patch.object(hybridizer, "launch") as launch:
            with self.assertRaisesRegex(ValueError, "32-bit"):
                shifted(2, 2**31 - 1, None)
            with self.assertRaisesRegex(ValueError, "32-bit"):
                wide(2, 65536, None)
            with self.assertRaisesRegex(ValueError, "64 bits"):
                wide(4, 2**31 - 1, None)
            launch.assert_not_called()

    def test_invalid_nested_prange(self):
        def forward_reference(n):
            for i in prange(j):  # noqa: F821 -- the inner index is deliberately unavailable
                for j in prange(n):
                    pass

        def dependent_step(n):
            for i in prange(n):
                for j in prange(0, n, i + 1):
                    pass

        def nonlinear(n):
            for i in prange(n):
                for j in prange(i * i):
                    pass

        def intervening(n, a):
            for i in prange(n):
                a[i] = 0
                for j in prange(n):
                    pass

        def repeated_index(n):
            for i in prange(n):
                for i in prange(n):
                    pass

        def too_deep(n):
            for i in prange(n):
                for j in prange(n):
                    for k in prange(n):
                        for t in prange(n):
                            pass

        def square(n, a):
            for i in prange(n):
                for j in prange(n):
                    a[i, j] = 1.0

        for fn in (forward_reference, dependent_step, nonlinear, intervening, repeated_index, too_deep):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(ValueError, "prange"):
                parallel(fn)
        with self.assertRaisesRegex(ValueError, "1024"):
            parallel(threads=64)(square)

    def test_invalid_prange(self):
        def escaped_scalar(n, out):
            for i in prange(n):
                temp = i * 2
            for i in prange(n):
                out[i] = temp

        def escaped_index(n, out):
            for i in prange(n):
                out[i] = 1.0
            for j in prange(n):
                out[j] = i

        def read_before_reassign(n, out):
            for i in prange(n):
                temp = i * 2
            for i in prange(n):
                temp += 1
                out[i] = temp

        def conditional_reassign(n, out):
            for i in prange(n):
                temp = i * 2
            for i in prange(n):
                if i > 0:
                    temp = i
                out[i] = temp

        def reduction(n):
            total = 0
            for i in prange(n):
                total += i
            return total

        def leaked(n):
            for i in prange(n):
                value = i
            return value

        def overwrite(n):
            for i in prange(0, n, 2):
                i += 1

        def index(n):
            for i in prange(n):
                pass
            return i

        def alias(n):
            selected = prange
            for i in range(n):
                for j in selected(n):
                    pass

        def misplaced(n):
            for i in range(n):
                list(marked(i))

        def shadow(n, marked):
            for i in range(n):
                for j in marked(n):
                    pass

        def for_else(n):
            for i in prange(n):
                if i == 1:
                    break
            else:
                pass

        for fn in (escaped_scalar, escaped_index, read_before_reassign, conditional_reassign,
                   reduction, leaked, overwrite, index, alias, misplaced, shadow, for_else):
            with self.subTest(function=fn.__name__), self.assertRaisesRegex(ValueError, "prange"):
                parallel(fn)
        with self.assertRaisesRegex(ValueError, "collapse"):
            parallel(collapse=2)(reduction)

    def test_preparation_and_inspection(self):
        with patch.object(hybridizer, "compile", wraps=hybridizer.compile) as compile_kernel:
            run = parallel(scale)
            self.assertEqual(inspect.signature(run), inspect.signature(scale))
            self.assertEqual(run.__doc__, scale.__doc__)
            self.assertIs(run.__wrapped__, scale)
            self.assertIn("while i < n:", inspect.getsource(run.lowered))
            for target in ("cuda", "hip", "metal"):
                kernel = hybridizer.processfunction(run.lowered, target=target)
                self.assertEqual(kernel["target"], target)
                self.assertEqual(kernel["argdirections"], ["inout", "in", "out", "inout"])
                self.assertIn("blockIdx", kernel["source"])
            compile_kernel.assert_not_called()
            self.assertIs(run.prepare(), run)
            self.assertIn("scale", run.source)
            run(1, numpy.ones(1), numpy.empty(1))
            self.assertEqual(compile_kernel.call_count, 1)

    def test_grid_stride_and_binding(self):
        run = parallel(threads=4, blocks=2)(scale)
        x = numpy.arange(31, dtype=numpy.float64)
        y = numpy.empty_like(x)
        expected = numpy.empty_like(x)
        with patch.object(hybridizer, "launch", wraps=hybridizer.launch) as launch, \
                patch.object(hybridizer, "compile", wraps=hybridizer.compile) as compile_kernel:
            self.assertIsNone(run(numpy.int64(x.size), x, y))
            self.assertEqual(launch.call_args.args[1:9], (2, 1, 1, 4, 1, 1, 0, 0))
            scale(x.size, x, expected)
            numpy.testing.assert_array_equal(y, expected)
            run.with_options(arrays="copy")(3, x[:3], y[:3], factor=5.0)
            self.assertEqual(launch.call_args.args[1:9], (1, 1, 1, 4, 1, 1, 0, 0))
            self.assertEqual(launch.call_args.kwargs, {"arrays": "copy"})
            numpy.testing.assert_array_equal(y[:3], x[:3] * 5.0)
            self.assertEqual(compile_kernel.call_count, 1)
        with self.assertRaises(TypeError):
            run(x.size, x, y, 5.0)
        with self.assertRaises(TypeError):
            run(n=x.size, inputs=x, arrays=y)
        with self.assertRaises(TypeError):
            run(x.size, x)

    def test_recompile_after_switching_backend(self):
        if self.backend == "python":
            self.skipTest("select a GPU backend to check switching between GPU and Python")
        run = parallel(scale)
        x = numpy.arange(7, dtype=numpy.float64)
        y = numpy.empty_like(x)
        try:
            with patch.object(hybridizer, "compile", wraps=hybridizer.compile) as compile_kernel:
                for backend in ("python", self.backend, "python"):
                    hybridizer.init(backend)
                    y.fill(-1.0)
                    run(len(x), x, y)
                    numpy.testing.assert_array_equal(y, 2.0 * x)
                self.assertEqual(compile_kernel.call_count, 3)
        finally:
            hybridizer.init(self.backend)

    def test_runtime_checks_still_apply(self):
        run = parallel(scale)
        x = numpy.ones(5)
        with self.assertRaisesRegex(RuntimeError, "float64"):
            run(len(x), x.astype(numpy.float32), numpy.empty_like(x))
        with self.assertRaises(IndexError):
            run(len(x), x, numpy.empty(4))

    def test_device_arrays(self):
        x = numpy.arange(37, dtype=numpy.float64)
        src = hybridizer.device_array(x)
        dst = hybridizer.device_empty(x.shape)
        try:
            parallel(scale).with_options(arrays="copy")(len(x), src, dst)
            numpy.testing.assert_array_equal(dst.to_host(), 2.0 * x)
        finally:
            dst.free()
            src.free()

    def test_no_launch_for_empty_ranges(self):
        run = parallel(scale)
        with patch.object(hybridizer, "processfunction") as transcode, patch.object(hybridizer, "launch") as launch:
            for n in (0, -2):
                run(n, None, None)
                paint(width=n, height=2, grid=None)
                paint(width=None, height=n, grid=None)
            with self.assertRaises(TypeError):
                run(1.0, None, None)
            transcode.assert_not_called()
            launch.assert_not_called()

    def test_large_bounds(self):
        run = parallel(scale)
        with patch.object(hybridizer, "launch") as launch:
            with self.assertRaisesRegex(ValueError, "32-bit"):
                run(2**31, None, None)
            launch.assert_not_called()
            run(2**31 - 1, None, None)
            self.assertEqual(launch.call_args.args[1:9], (256, 1, 1, 128, 1, 1, 0, 0))
        with self.assertRaisesRegex(ValueError, "stride"):
            parallel(threads=128, blocks=2**24)

    def test_block_cooperation_requires_low_level_kernels(self):
        def waits(n):
            for i in range(n):
                wait_for_block()

        def uses_shared(n):
            for i in range(n):
                buf = hybridizer.shared(numpy.float64, 32)
                buf[i] = i

        for fn in (waits, uses_shared):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(ValueError, "syncthreads"):
                parallel(fn).prepare()

    def test_grid_stride_on_both_axes(self):
        for shape in ((7, 11), (3, 1), (1, 7)):
            image = numpy.zeros(shape)
            height, width = shape
            paint(grid=image, height=height, width=width)
            numpy.testing.assert_array_equal(image, numpy.arange(1, image.size + 1).reshape(shape))

    def test_no_name_capture(self):
        @parallel(threads=2, blocks=1)
        def add(n, arrays, stride, threadIdx, blockDim):
            for i in range(n):
                arrays[i] = stride + threadIdx + blockDim + i

        out = numpy.empty(19)
        add.with_options(arrays="copy")(19, stride=1, arrays=out, threadIdx=2, blockDim=3)
        numpy.testing.assert_array_equal(out, numpy.arange(19) + 6)

    def test_sequential_inner_loop(self):
        @parallel
        def sum_series(n: int, out):
            for i in range(n):
                total = 0.0
                for j in range(i):
                    if j == 2:
                        continue
                    if j == 5:
                        break
                    total += j
                out[i] = total

        out = numpy.empty(17)
        expected = numpy.empty_like(out)
        sum_series.__wrapped__(len(out), expected)
        sum_series(len(out), out)
        numpy.testing.assert_array_equal(out, expected)

    def test_definition_expressions_are_not_repeated(self):
        events = []

        def once(name, value):
            events.append(name)
            return value

        @parallel
        def defined_once(n: once("annotation", int), out, factor=once("default", 2)):  # noqa: B008
            for i in range(n):
                out[i] = factor

        self.assertEqual(defined_once.__annotations__, {"n": int})
        self.assertEqual(defined_once.with_options(arrays="copy").__annotations__, {"n": int})
        inspect.signature(defined_once)
        inspect.signature(defined_once.lowered)
        self.assertCountEqual(events, ["annotation", "default"])

    def test_source_is_required(self):
        with patch.object(inspect, "getsource", side_effect=OSError), \
                self.assertRaisesRegex(ValueError, "source"):
            parallel(scale)

    def test_invalid_options(self):
        for options in ({"threads": -1}, {"threads": 2.5}, {"threads": 1025},
                        {"blocks": 0}, {"collapse": 3}, {"collapse": 2, "threads": 64}):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, "@parallel"):
                parallel(**options)
        with self.assertRaisesRegex(ValueError, "arrays"):
            paint.with_options(arrays="auto")

    def test_invalid_loops(self):
        def bad_range(n):
            for i in range(1, n):
                pass

        def missing_bound(n):
            for i in range(OTHER):
                pass

        def two_loops(n):
            for i in range(n):
                pass
            for j in range(n):
                pass

        def for_else(n):
            for i in range(n):
                if i == 0:
                    break
            else:
                pass

        def reassigned(n):
            for i in range(n):
                i -= 1

        def changed_bound(n):
            for i in range(n):
                n += 1

        def escapes(n):
            for i in range(n):
                return i

        def stops(n):
            for i in range(n):
                break

        def skips(n):
            for i in range(n):
                continue

        def variadic(n, *args):
            for i in range(n):
                pass

        def closure(n):
            for i in range(n):
                self.fail()

        for fn in (bad_range, missing_bound, two_loops, for_else, reassigned, changed_bound,
                   escapes, stops, skips, variadic, closure):
            with self.subTest(function=fn.__name__), self.assertRaisesRegex(ValueError, "@parallel"):
                parallel(fn)
        with self.assertRaisesRegex(ValueError, "single outer for"):
            parallel(collapse=2)(scale)


if __name__ == "__main__":
    unittest.main()
