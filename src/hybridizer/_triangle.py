# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Number the points of an affine prange domain for one kernel launch.

A 2D domain with a unit inner step is numbered point by point: row
lengths are affine, so a thread inverts a quadratic to find its row.
Other dependent domains run on an enclosing grid with a bounds check.
"""

import ast
import itertools
import math
import operator
import types

from .intrinsics import intrinsic


def _integer(value):
    value = operator.index(value)
    if not -2**31 <= value < 2**31:
        raise ValueError("@parallel: dependent prange arguments must fit in signed 32-bit integers")
    return value


class Envelope:
    """A range of ordinals broad enough for every row of a dependent axis."""

    start = 0

    def __init__(self, parents, bounds, values, step):
        self.values = tuple(_integer(v) for v in values)
        self.step = _integer(step)
        if self.step == 0:
            raise ValueError("@parallel: prange step cannot be zero")

        # For a fixed sign of step, the row length is monotone in the
        # signed span. Affine spans reach their maximum at a corner. An
        # ordinary outer range may itself be descending or non-unit.
        ends = [r.limits if isinstance(r, Envelope) else (r[0], r[-1]) for r in parents]
        starts, stops = [], []
        stride = abs(self.step)
        self.length = 0
        for corner in itertools.product(*ends):
            first, stop, *terms = bounds(*corner, *self.values)
            _integer(first)
            if any(not -2**63 <= term < 2**63 for term in terms):
                raise ValueError("@parallel: dependent prange arithmetic exceeds 64 bits")
            starts.append(first)
            stops.append(stop)
            span = stop - first if self.step > 0 else first - stop
            self.length = max(self.length, (span + stride - 1) // stride)
        if self.length >= 2**31:
            raise ValueError("@parallel: dependent prange length exceeds the 32-bit limit")

        # For a third axis, enclose all possible indices, not just those
        # in nonempty corner rows. Interior rows can extend beyond those.
        if self.step > 0:
            self.limits = min(starts), max(stops) - 1
        else:
            self.limits = min(stops) + 1, max(starts)

    def __len__(self):
        return self.length


class Triangle(Envelope):
    """Exactly the points of a 2D domain whose rows have affine lengths."""

    def __init__(self, parents, bounds, values, step):
        super().__init__(parents, bounds, values, step)
        (outer,) = parents
        if not all(-2**31 <= value < 2**31 for value in (outer.start, outer.step)):
            raise ValueError("@parallel: prange start and step must fit in signed 32-bit integers")
        try:
            count = len(outer)
        except OverflowError:
            count = 2**31
        if count >= 2**31:
            raise ValueError("@parallel: prange length exceeds the 32-bit limit")

        def span(row):
            first, stop = bounds(outer[row], *self.values)[:2]
            return stop - first if self.step > 0 else first - stop

        # A row has max(0, s0 + s1 * row) points, so the nonempty rows form
        # one interval. Within it the length is exactly A + B * row.
        s0 = span(0)
        s1 = span(1) - s0 if count > 1 else 0
        if s1 > 0:
            low, high = max(0, -((s0 - 1) // s1)), count
        elif s1 < 0:
            low, high = 0, min(count, (s0 - 1) // -s1 + 1)
        else:
            low, high = 0, count if s0 > 0 else 0
        self.rows = max(0, high - low)
        self.first_row = low
        self.first_length = s0 + s1 * low if self.rows else 0
        # Both fit in 32 bits: a row length, and a difference of two over rows - 1.
        self.growth = s1 if self.rows > 1 else 0
        self.total = self._points(self.first_length, self.rows)

    def _points(self, first_length, rows):
        return rows * first_length + self.growth * rows * (rows - 1) // 2

    def __len__(self):
        return self.total

    def __bool__(self):
        return self.total > 0

    def chunks(self, limit):
        """Consecutive row blocks, one launch each, whose rows times the
        longest row is at most limit, so the device can count in 32 bits."""
        row, end = self.first_row, self.first_row + self.rows
        while row < end:
            length = self.first_length + self.growth * (row - self.first_row)
            low, high = 1, end - row  # One row always fits.
            while low < high:
                middle = (low + high + 1) // 2
                if middle * max(length, length + self.growth * (middle - 1)) <= limit:
                    low = middle
                else:
                    high = middle - 1
            points = self._points(length, low)
            yield types.SimpleNamespace(first_row=row, rows=low, first_length=length,
                                        growth=self.growth, range=range(points))
            row += low


def _before(first, growth, row):
    return row * first + growth * (row - 1) * row // 2


@intrinsic("hybpython::triangle_row", returns=int)
def triangle_row(first, growth, point, rows):
    """The row of a point; the runtime header estimates it in float first."""
    twice = 2.0 * first - growth
    root = math.sqrt(max(0.0, twice * twice + 8.0 * growth * point))
    estimate = 4.0 * point / (twice + root) if twice > 0.0 else (root - twice) / (2.0 * growth)
    row = int(estimate) if estimate < rows else rows - 1
    while _before(first, growth, row) > point:
        row -= 1
    while _before(first, growth, row + 1) <= point:
        row += 1
    return row


@intrinsic("hybpython::triangle_offset", returns=int)
def triangle_offset(first, growth, point, row):
    """The position of a point within its row."""
    return point - _before(first, growth, row)


def unit_step(loop):
    """Only a literal unit step keeps every row length affine."""
    args = loop.iter.args
    if len(args) < 3:
        return 1
    step = args[2]
    if isinstance(step, ast.UnaryOp) and isinstance(step.op, ast.USub):
        sign, step = -1, step.operand
    else:
        sign = 1
    if isinstance(step, ast.Constant) and type(step.value) is int and step.value == 1:
        return sign
    return None


def depends(expr, parents):
    return any(isinstance(node, ast.Name) and node.id in parents for node in ast.walk(expr))


def _affine_bounds(loop, parents, iterator, helper, fresh, bindings):
    """Return the device start and stop, and the host domain expression."""
    suffix = f"_{len(parents) + 1}"
    values, names, terms = [], [], []

    def affine(expr):
        # Hoist every independent subtree (e.g. len(a)) exactly once.
        # The host corner calculation and device guard share its integer.
        if isinstance(expr, ast.Name) and expr.id in parents:
            return expr.id
        if not depends(expr, parents):
            if isinstance(expr, ast.Constant) and type(expr.value) is int and -2**31 <= expr.value < 2**31:
                return str(expr.value)
            name = fresh(f"parallel_value{suffix}_{len(names)}")
            bindings[name] = f"{iterator}.values[{len(names)}]"
            names.append(name)
            values.append(expr)
            return name
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
            sign = "-" if isinstance(expr.op, ast.USub) else "+"
            term = f"({sign}{affine(expr.operand)})"
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult)):
            if isinstance(expr.op, ast.Mult) and depends(expr.left, parents) and depends(expr.right, parents):
                raise ValueError("@parallel: prange bounds must be affine in the outer indices")
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(expr.op)]
            term = f"({affine(expr.left)} {op} {affine(expr.right)})"
        else:
            raise ValueError("@parallel: prange bounds must be affine in the outer indices")  # noqa: TRY004
        # Every intermediate is itself affine. Check its extrema on the
        # host before using signed 64-bit index arithmetic on the device.
        terms.append(term)
        return term

    args = loop.iter.args
    first = "0" if len(args) == 1 else affine(args[0])
    stop = affine(args[0] if len(args) == 1 else args[1])
    step = args[2] if len(args) == 3 else ast.Constant(value=1)
    if depends(step, parents):
        raise ValueError("@parallel: prange step cannot depend on an outer index")

    inputs = ", ".join((*parents, *names))
    outputs = ", ".join((first, stop, *terms))
    corners = ", ".join(parents.values())
    expression = ast.parse(f"{helper}(({corners},), lambda {inputs}: ({outputs}), (), 1)", mode="eval").body
    expression.args[2].elts = values
    expression.args[3] = step
    return first, stop, expression


def dependent_axis(loop, parents, iterator, helper, fresh, bindings):
    """Build the host envelope and the matching index and guard on device."""
    suffix = f"_{len(parents) + 1}"
    args = loop.iter.args
    first, stop, expression = _affine_bounds(loop, parents, iterator, helper, fresh, bindings)

    target = loop.target.id
    index = target
    guard = f"{target} < {stop}"
    body = []
    if len(args) > 1:
        index = fresh("parallel_index" + suffix)
        stride = fresh("parallel_step" + suffix)
        bindings[stride] = f"{iterator}.step"
        body = ast.parse(f"{target} = {first} + {index} * {stride}").body
        if len(args) == 3:
            guard = f"({stride} > 0 and {target} < {stop}) or ({stride} < 0 and {target} > {stop})"
    body.extend(ast.parse(f"if {guard}: pass").body)
    return index, expression, body


def triangle_axes(outer, inner, iterators, helper, fresh, bindings, row_of, offset_of):
    """Recover both indices from a point number, with no point to skip.

    Row r holds A + B * r points, so the points before it number
    S(r) = A * r + B * r * (r - 1) / 2. triangle_row inverts S, and
    triangle_offset gives the point's place in its row.
    Returns the point index, the statements and the per-launch fields.
    """
    outer_iterator, iterator = iterators
    parents = {outer.target.id: outer_iterator}
    first, _, expression = _affine_bounds(inner, parents, iterator, helper, fresh, bindings)
    names = {key: fresh(f"parallel_{key}") for key in (
        "point", "first_row", "rows", "first_length", "growth", "row")}
    fields = {names[key]: key for key in ("first_row", "rows", "first_length", "growth")}
    bindings.update(dict.fromkeys(fields, iterator))
    n = types.SimpleNamespace(**names)
    # Promote to 64 bits before the outer start and step apply.
    row = f"int({n.first_row} + {n.row})"
    if len(outer.iter.args) > 1:
        start, step = fresh("parallel_start"), fresh("parallel_step")
        bindings[start], bindings[step] = f"{outer_iterator}.start", f"{outer_iterator}.step"
        row = f"{start} + {row} * {step}"
    offset = f"int({offset_of}({n.first_length}, {n.growth}, {n.point}, {n.row}))"
    if unit_step(inner) < 0:
        offset = f"{first} - ({offset})"
    elif first != "0":
        offset = f"{first} + ({offset})"
    body = ast.parse(f"""\
{n.row} = {row_of}({n.first_length}, {n.growth}, {n.point}, {n.rows})
{outer.target.id} = {row}
{inner.target.id} = {offset}
""").body
    return n.point, expression, body, fields
