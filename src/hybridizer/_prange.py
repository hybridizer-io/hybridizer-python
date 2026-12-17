# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Split marked loops into a host function and one range kernel per site."""

import __future__

import ast
import collections
import copy
import functools

import hybridizer

from ._triangle import (
    Envelope,
    Triangle,
    dependent_axis,
    depends,
    triangle_axes,
    triangle_offset,
    triangle_row,
    unit_step,
)

# One kernel: its AST, grid dimensions, arguments replaced at each launch
# (name -> attribute of a Triangle chunk) and extra globals it reads.
Site = collections.namedtuple("Site", "function depth fields names")


def prange(*args):
    """Like range. Inside @parallel, mark one axis of a device loop nest."""
    return range(*args)


def _marked_loops(fn, f):
    # Recognise imports by identity, not just spelling. A misplaced marker
    # must never cause the surrounding ordinary range to be distributed.
    markers = set()
    loops = []
    locals_ = set(fn.__code__.co_varnames) | set(fn.__code__.co_cellvars)
    for statement in f.body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and node.id not in locals_:
                value = fn.__globals__.get(node.id)
                if value is prange:
                    markers.add(node)
                elif node.id == "prange":
                    raise ValueError("@parallel: use the imported hybridizer.prange")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in locals_
                  and (node.func.id == "prange" or fn.__globals__.get(node.func.id) is prange)):
                raise ValueError("@parallel: cannot shadow a call to hybridizer.prange")
            elif isinstance(node, ast.Attribute) and node.attr == "prange":
                if (not isinstance(node.value, ast.Name)
                        or fn.__globals__.get(node.value.id) is not hybridizer
                        or node.value.id in locals_):
                    raise ValueError("@parallel: expected hybridizer.prange")
                markers.add(node)
            elif isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
                loops.append(node)
            elif isinstance(node, ast.alias) and node.name == "prange":
                raise ValueError("@parallel: import prange at module scope")
    marked = [loop for loop in loops if loop.iter.func in markers]
    if len(marked) != len(markers):
        raise ValueError("@parallel: use prange directly in 'for i in prange(...)'")
    for loop in marked:
        if (not isinstance(loop.target, ast.Name) or loop.orelse or loop.iter.keywords
                or not 1 <= len(loop.iter.args) <= 3
                or any(isinstance(arg, ast.Starred) for arg in loop.iter.args)):
            raise ValueError("@parallel: expected 'for i in prange(...)' with 1 to 3 arguments and no else")
    # ast.walk is breadth-first: a site in an if may precede a shallower one.
    return sorted(marked, key=lambda loop: loop.lineno)


def _at_loop(source, loop):
    """Report launch failures at the marked loop in the user's file."""
    statements = ast.parse(source).body
    for statement in statements:
        for node in ast.walk(statement):
            ast.copy_location(node, loop)
    return statements


def _launch_site(nest, site, launch, iterators, arguments):
    # Evaluate each range or envelope once, outermost first. An empty axis
    # skips both the remaining range expressions and the kernel arguments.
    call = ", ".join(f"{name}={value}" for name, value in arguments.items())
    body = _at_loop(f"{launch}({site}, {call})", nest[-1])
    for loop, (iterator, expression) in zip(reversed(nest), reversed(iterators)):
        guard = _at_loop(f"{iterator} = None\nif {iterator}: pass", loop)
        guard[0].value = expression
        guard[1].body = body
        body = guard
    return body


def _host_function(fn, f, replacements, launch, helpers):
    class ReplaceLoops(ast.NodeTransformer):
        def visit_For(self, node):
            return replacements[node] if node in replacements else self.generic_visit(node)

    host = ReplaceLoops().visit(f)
    host.args.posonlyargs[:0] = [ast.arg(arg=name) for name in (*helpers, launch)]
    tree = ast.fix_missing_locations(ast.Module(body=[host], type_ignores=[]))
    ast.increment_lineno(tree, fn.__code__.co_firstlineno - 1)
    # No decorators, default expressions or annotations run a second time.
    code = compile(tree, fn.__code__.co_filename, "exec", flags=__future__.annotations.compiler_flag,
                   dont_inherit=True)
    local = {}
    exec(code, fn.__globals__, local)  # noqa: S102 -- the host def with launches in place of marked loops
    result = local[fn.__name__]
    return functools.partial(result, *helpers.values()) if helpers else result


def _exact(nest):
    """A 2D nest with a dependent inner axis and a literal unit step."""
    return (len(nest) == 2 and depends(nest[1].iter, {nest[0].target.id})
            and unit_step(nest[1]) is not None)


def _axes(nest, available, fresh, helpers, iterators, ranges, body, bindings):
    """Map each axis to a grid dimension, guarding dependent ranges."""
    parents = {}
    for axis, loop in enumerate(nest):
        suffix = f"_{axis + 1}" if axis else ""
        iterator = fresh("parallel_range" + suffix)
        args = loop.iter.args
        # The dispatcher replaces each range with its checked length.
        # Even two uses of prange(n) need distinct range arguments.
        if (len(args) == 1 and isinstance(args[0], ast.Name)
                and args[0].id in available and args[0].id not in bindings):
            bound = args[0].id
        else:
            bound = fresh("parallel_count" + suffix)
        bindings[bound] = iterator

        # A non-unit or descending range uses a zero-based iteration number.
        # Restore the original indices only inside the innermost loop so the
        # generated range nest can use the same lowering as collapse=2.
        index = loop.target.id
        expression = loop.iter
        if depends(loop.iter, parents):
            helper = fresh("parallel_envelope")
            helpers[helper] = Envelope
            index, expression, guarded = dependent_axis(loop, parents, iterator, helper, fresh, bindings)
            body.extend(guarded)
            # Later dependent axes may use this index only in valid rows.
            body = guarded[-1].body
            body.clear()
        elif len(args) > 1:
            index = fresh("parallel_index" + suffix)
            start, step = fresh("parallel_start" + suffix), fresh("parallel_step" + suffix)
            bindings[start], bindings[step] = f"{iterator}.start", f"{iterator}.step"
            body.extend(ast.parse(f"{loop.target.id} = {start} + {index} * {step}").body)
        parents[loop.target.id] = iterator
        iterators.append((iterator, expression))
        ranges.append(ast.parse(f"for {index} in range({bound}): pass").body[0])
    return body


def _kernel(f, nest, available, reads, fresh, helpers):
    iterators, ranges, indices = [], [], []
    body = indices
    bindings, fields, names = {}, {}, {}
    if _exact(nest):
        # One axis of point numbers: no thread lands outside the domain.
        pair = fresh("parallel_range"), fresh("parallel_range_2")
        helper = fresh("parallel_triangle")
        helpers[helper] = Triangle
        intrinsics = fresh("parallel_triangle_row"), fresh("parallel_triangle_offset")
        names.update(zip(intrinsics, (triangle_row, triangle_offset)))
        point, expression, body, fields = triangle_axes(*nest, pair, helper, fresh, bindings, *intrinsics)
        bound = fresh("parallel_count")
        bindings[bound] = pair[1]
        fields[bound] = "range"
        iterators = [(pair[0], nest[0].iter), (pair[1], expression)]
        ranges.append(ast.parse(f"for {point} in range({bound}): pass").body[0])
        indices = body
    else:
        body = _axes(nest, available, fresh, helpers, iterators, ranges, body, bindings)

    # Keep the original argument order for captured parameters and locals,
    # then append synthetic count, start and step parameters as integers.
    arguments = {name: name for name in available if name in reads or name in bindings}
    arguments.update(bindings)
    kernel = copy.copy(f)
    kernel.returns = None  # The host owns the return value.
    kernel.args = copy.copy(f.args)
    kernel.args.posonlyargs = []
    kernel.args.args = [available.get(name) or ast.arg(arg=name, annotation=ast.Name(id="int", ctx=ast.Load()))
                        for name in arguments]
    body.extend(nest[-1].body)
    kernel.body = indices
    for loop in reversed(ranges):
        loop.body = kernel.body
        kernel.body = [loop]
    ast.fix_missing_locations(kernel)
    return Site(kernel, len(ranges), fields, names), iterators, arguments


def _check_private(body, unbound):
    """Names private to other sites can be reused after a local definition."""
    for stmt in body:
        if not unbound:
            break
        # A branch may not run, and a sequential loop may be empty.
        header = stmt
        if isinstance(stmt, ast.For):
            header = stmt.iter
        elif isinstance(stmt, (ast.If, ast.While)):
            header = stmt.test
        reads = {node.id for node in ast.walk(header)
                 if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            reads.add(stmt.target.id)  # x += 1 reads x even though its context is Store.
        leaked = reads & unbound
        if leaked:
            raise ValueError(f"@parallel: '{min(leaked)}' is private to another prange loop; "
                             "pass results through arrays")
        if isinstance(stmt, ast.If):
            unbound = _check_private(stmt.body, unbound) | _check_private(stmt.orelse, unbound)
        elif isinstance(stmt, (ast.For, ast.While)):
            inner = unbound
            if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                inner = unbound - {stmt.target.id}
            _check_private(stmt.body, inner)
            _check_private(stmt.orelse, unbound)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            unbound = unbound - {node.id for target in targets for node in ast.walk(target)
                                 if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    return unbound


def split_prange(fn, f, collapse, fresh):
    """Return kernel ASTs in source order and, for prange, their host callable."""
    loops = _marked_loops(fn, f)
    if not loops:
        return [Site(f, collapse, {}, {})], None
    if collapse != 1:
        raise ValueError("@parallel: use two ordinary range loops with collapse=2")

    # In source order, another axis of the same kernel is always the
    # immediate and only statement in the preceding marked loop.
    nests = []
    for loop in loops:
        if nests and nests[-1][-1].body == [loop]:
            nests[-1].append(loop)
        else:
            nests.append([loop])

    # Exclude the innermost device body and all indices from the host, but
    # keep the range expressions there, even inside a sequential host loop.
    device = set()
    private = set()
    reused = set()
    sites = []
    for nest in nests:
        if len(nest) > 3:
            raise ValueError("@parallel: at most three nested prange loops are supported")
        indices = {loop.target.id for loop in nest}
        if len(indices) != len(nest):
            raise ValueError("@parallel: nested prange indices must be distinct")
        outer = set()
        for loop in nest:
            for node in ast.walk(loop.iter):
                if isinstance(node, ast.Name) and node.id in indices:
                    if node.id not in outer:
                        raise ValueError(f"@parallel: prange cannot use current or later index '{node.id}'")
                    device.add(node)
            outer.add(loop.target.id)
        nodes = {node for stmt in nest[-1].body for node in ast.walk(stmt)}
        if not nodes.isdisjoint(loops):
            raise ValueError("@parallel: prange loops must be perfectly nested with no intervening statements")
        names = [node for node in nodes if isinstance(node, ast.Name)]
        assigned = {node.id for node in names if not isinstance(node.ctx, ast.Load)}
        if assigned & indices:
            raise ValueError(f"@parallel: cannot reassign prange index '{min(assigned & indices)}'")
        assigned.update(indices)
        reads = {node.id for node in names if isinstance(node.ctx, ast.Load)}
        sites.append((nest, assigned, reads))
        reused.update(private & assigned)
        private.update(assigned)
        device.update(nodes)
        device.update(loop.target for loop in nest)

    host = [node for stmt in f.body for node in ast.walk(stmt) if node not in device]
    if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                             ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal)) for node in host):
        raise ValueError("@parallel: prange does not support nested definitions, generators or global writes")

    params = {arg.arg: arg for arg in f.args.posonlyargs + f.args.args}
    host_names = set(params) | {node.id for node in host if isinstance(node, ast.Name)}
    conflict = private & host_names
    if conflict:
        raise ValueError(f"@parallel: cannot assign host variable '{min(conflict)}' in prange or "
                         "use a prange local on the host; write results into arrays")

    annotations = {node.target.id: node.annotation for node in host
                   if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}
    names = dict.fromkeys((*params, *fn.__code__.co_varnames, *fn.__code__.co_cellvars))
    available = {name: params.get(name) or ast.arg(arg=name, annotation=annotations.get(name))
                 for name in names if name not in private}

    launch = fresh("parallel_launch")
    kernels, replacements, helpers = [], {}, {}
    for site, (nest, assigned, reads) in enumerate(sites):
        other_locals = (private - assigned) | reused
        _check_private(nest[-1].body, other_locals - {loop.target.id for loop in nest})
        kernel, iterators, arguments = _kernel(f, nest, available, reads, fresh, helpers)
        if len(sites) > 1:
            kernel.function.name = f"{f.name}_prange_{site + 1}"
        kernels.append(kernel)
        replacements[nest[0]] = _launch_site(nest, site, launch, iterators, arguments)
    return kernels, _host_function(fn, f, replacements, launch, helpers)
