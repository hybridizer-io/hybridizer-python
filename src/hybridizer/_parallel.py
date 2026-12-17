# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Turn independent range loops into an ordinary Hybridizer kernel."""

import __future__

import ast
import functools
import inspect
import itertools
import linecache
import operator
import textwrap
import weakref

import hybridizer

from . import _dispatch, _interpreter
from ._prange import prange, split_prange

__all__ = ["parallel", "prange"]

_INT_MAX = 2**31 - 1
_DEFAULT_THREADS = {1: 128, 2: 16, 3: 8}


def _block_width(threads, blocks, dimensions):
    width = _DEFAULT_THREADS[dimensions] if threads is None else threads
    if width ** dimensions > 1024:
        raise ValueError("@parallel: at most 1024 threads per block")
    if blocks * width > _INT_MAX:
        raise ValueError("@parallel: grid stride must fit in a signed 32-bit integer")
    return width


def parallel(function=None, *, threads=None, blocks=256, collapse=1):
    """Run a function's outer `for i in range(n)` on the selected backend.

    The bound must be an integer parameter up to 2**31 - 1. You are
    responsible for independence between iterations, including aliases.
    collapse=2 distributes two perfectly nested loops, inner on x, outer on y.
    threads sets the block size per axis (128 in 1D, 16 in 2D, 8 in 3D).
    blocks caps the number of blocks per axis.

    Alternatively, mark one or more loops with prange(stop) or
    prange(start, stop[, step]). Two or three perfectly nested prange loops
    run as one kernel, innermost on x. Inner start and stop expressions may
    be affine in the outer indices, as in prange(i + 1). The step must be
    independent of those indices. With two loops and an inner step of 1 or
    -1, one thread runs per point of the domain, and blocks caps the
    blocks of that single axis at blocks**2. Other dependent domains run
    on an enclosing grid. Each start and step must fit a signed 32-bit
    integer, with at most 2**31 - 1 iterations per axis.
    Each kernel finishes before host execution resumes. Enclosing range
    loops and return statements run on the host. Pass results in arrays.
    Kernels compile on first non-empty use. f.prepare() compiles all
    kernels ahead of time. f.source shows the generated device code and
    f.lowered exposes the grid-stride function for processfunction, or
    a tuple of functions in source order for multiple kernels.
    Use f.with_options(arrays="copy")(*args) for explicit transfers.
    """
    if type(collapse) is not int or collapse not in (1, 2):
        raise ValueError("@parallel: collapse must be 1 or 2")
    if type(blocks) is not int or blocks <= 0:
        raise ValueError("@parallel: blocks must be a positive integer")
    if threads is not None:
        if type(threads) is not int or threads <= 0:
            raise ValueError("@parallel: threads must be a positive integer")
        _block_width(threads, blocks, collapse)

    def decorate(fn):
        return _Parallel(fn, threads, blocks, collapse)

    return decorate if function is None else decorate(function)


def _outer_loop(body, parameters):
    if len(body) != 1 or not isinstance(body[0], ast.For):
        raise ValueError("@parallel: expected a single outer for loop per parallel dimension")
    loop = body[0]
    call = loop.iter
    if (loop.orelse or not isinstance(loop.target, ast.Name)
            or not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
            or call.func.id != "range" or call.keywords or len(call.args) != 1
            or not isinstance(call.args[0], ast.Name) or call.args[0].id not in parameters):
        raise ValueError("@parallel: expected 'for i in range(n)' with n a parameter and no else")
    return loop.target.id, call.args[0].id, loop.body


def _check_body(node, protected, sequential=False):
    if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal,
                         ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        raise ValueError(f"@parallel: unsupported statement {type(node).__name__}")  # noqa: TRY004
    if not sequential and isinstance(node, (ast.Break, ast.Continue)):
        raise ValueError("@parallel: break and continue cannot target a parallel loop")
    if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and node.id in protected:
        raise ValueError(f"@parallel: cannot reassign loop index or bound '{node.id}'")
    # break and continue in an inner sequential loop retain their meaning.
    for child in ast.iter_child_nodes(node):
        nested = isinstance(node, (ast.For, ast.While)) and child in node.body
        _check_body(child, protected, sequential or nested)


def _lower(fn, parameters, collapse):
    try:
        source = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError) as exc:
        raise ValueError("@parallel: the function's Python source must be available") from exc
    tree = ast.parse(source)
    f = tree.body[0]
    if len(tree.body) != 1 or not isinstance(f, ast.FunctionDef) or f.name != fn.__name__:
        raise ValueError("@parallel: expected a Python function defined with def")
    if f.args.vararg or f.args.kwarg:
        raise ValueError("@parallel: *args and **kwargs are not supported")
    if fn.__closure__:
        raise ValueError("@parallel: closures are not supported, pass captured values as parameters")
    for name, builtin in (("range", range), ("int", int)):
        if name in fn.__code__.co_varnames or fn.__globals__.get(name, builtin) is not builtin:
            raise ValueError(f"@parallel: cannot shadow the builtin '{name}'")

    # The kernel is called positionally. Defaults are bound by the caller,
    # and annotations must stay in the source for In, Out and NDArray.
    f.decorator_list = []
    f.args.args.extend(f.args.kwonlyargs)
    f.args.kwonlyargs = []
    f.args.kw_defaults = []
    f.args.defaults = []

    used = set(parameters) | {node.id for node in ast.walk(f) if isinstance(node, ast.Name)}

    def fresh(name):
        while name in used:
            name += "_"
        return name

    sites, host = split_prange(fn, f, collapse, fresh)
    return [_Loop(fn, site, fresh) for site in sites], host


def _grid_stride(f, collapse, fresh):
    parameters = {arg.arg for arg in f.args.posonlyargs + f.args.args}
    body = f.body[1:] if ast.get_docstring(f) is not None else f.body
    loops = []
    for _ in range(collapse):
        index, bound, body = _outer_loop(body, parameters)
        if index in parameters or any(index == i for i, _ in loops):
            raise ValueError("@parallel: loop indices must be distinct from parameters and each other")
        loops.append((index, bound))
    protected = {name for loop in loops for name in loop}
    for statement in body:
        _check_body(statement, protected)

    intrinsics = {name: fresh(name) for name in ("blockIdx", "blockDim", "threadIdx", "gridDim")}
    # Build from the inside out so each axis restarts for its enclosing loops.
    # int(...) promotes the index to pylong, so the final increment can
    # pass INT_MAX even when the bound and stride are both 32-bit ints.
    block, size, thread, grid = intrinsics.values()
    loops.reverse()
    for axis, (index, bound) in zip("xyz", loops):
        stride = fresh("stride" if collapse == 1 else "stride_" + axis)
        skeleton = ast.parse(f"""\
{index} = int({block}.{axis} * {size}.{axis} + {thread}.{axis})
{stride} = {grid}.{axis} * {size}.{axis}
while {index} < {bound}:
    {index} += {stride}
""").body
        skeleton[-1].body[:0] = body
        body = skeleton
    f.body = body
    return ast.unparse(f) + "\n", intrinsics, [bound for _, bound in loops]


_filenames = itertools.count()


def _make_function(fn, name, source, intrinsics, names):
    # The native frontend reads inspect.getsource(). Keep the synthetic
    # file available exactly as long as the kernel can be transcoded.
    filename = f"<parallel-{name}-{next(_filenames)}>"
    namespace = fn.__globals__.copy()
    namespace.update({alias: getattr(hybridizer, name) for name, alias in intrinsics.items()})
    namespace.update(names)
    # Stringize the annotations: evaluating even a valid In[...] again
    # could call user code. No decorators or default expressions remain.
    code = compile(source, filename, "exec", flags=__future__.annotations.compiler_flag,
                   dont_inherit=True)
    local = {}
    exec(code, namespace, local)  # noqa: S102 -- one checked def, no definition-time calls
    lowered = local[name]
    # Threads can run different numbers of iterations in the last block.
    if _interpreter.may_reach_barrier(lowered, include_shared=True):
        raise ValueError("@parallel: shared memory and syncthreads require a low-level kernel")
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    weakref.finalize(lowered, linecache.cache.pop, filename, None)
    return lowered


class _Loop:
    """One independent compilation cache per loop, including conditional ones."""

    def __init__(self, fn, site, fresh):
        self._fn = fn
        self._name = site.function.name
        self._names = site.names
        # Arguments that change with each row block of a triangle.
        self.fields = site.fields
        self._source, self._intrinsics, self.bounds = _grid_stride(site.function, site.depth, fresh)
        self.kernel = None

    @functools.cached_property
    def lowered(self):
        # Wait until first use so globals defined later in the module exist.
        return _make_function(self._fn, self._name, self._source, self._intrinsics, self._names)

    def prepare(self):
        selection = _dispatch.backend_key()
        if self.kernel is None or self._selection != selection:
            self.kernel = hybridizer.compile(hybridizer.processfunction(self.lowered))
            self._selection = selection
        return self.kernel

    @property
    def source(self):
        kernel = self.prepare()
        if "source" not in kernel:
            raise RuntimeError(f"@parallel: no device source: {kernel.get('refused', self._name)}")
        return kernel["source"]


class _Parallel:
    def __init__(self, fn, threads, blocks, collapse):
        if not inspect.isfunction(fn):
            raise TypeError("@parallel: expected a Python function")
        functools.update_wrapper(self, fn, updated=())
        # On 3.14 update_wrapper copies __annotate__ instead. Share the
        # original function's annotations rather than evaluating a new copy.
        self.__annotations__ = fn.__annotations__
        self._signature = inspect.signature(fn)
        self._loops, self._host = _lower(fn, self._signature.parameters, collapse)
        # A single host function can mix 1D, 2D and 3D kernels.
        for loop in self._loops:
            loop.threads = _block_width(threads, blocks, len(loop.bounds))
            # A triangle numbers the points of two axes along one.
            loop.blocks = min(blocks * blocks, _INT_MAX // loop.threads) if loop.fields else blocks

    @functools.cached_property
    def lowered(self):
        """One function, or a tuple of functions in source order."""
        if len(self._loops) == 1:
            return self._loops[0].lowered
        return tuple(loop.lowered for loop in self._loops)

    def prepare(self):
        """Compile once for the current backend and device, and return self."""
        for loop in self._loops:
            loop.prepare()
        return self

    @property
    def source(self):
        """Device source generated for the selected backend."""
        return "\n\n".join(loop.source for loop in self._loops)

    def with_options(self, *, arrays):
        """Select array transfers for calls sharing this compiled kernel."""
        if not isinstance(arrays, str) or arrays not in ("map", "copy"):
            raise ValueError('@parallel: arrays must be "map" or "copy"')

        @functools.wraps(self.__wrapped__)
        def call(*args, **kwargs):
            return self._run(args, kwargs, arrays)

        call.__annotations__ = self.__annotations__
        return call

    def __call__(self, /, *args, **kwargs):
        return self._run(args, kwargs, "map")

    def _run(self, args, kwargs, arrays):
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if self._host is not None:
            def launch(site, /, **arguments):
                self._launch(self._loops[site], arguments, arrays)

            return self._host(launch, *bound.arguments.values())
        return self._launch(self._loops[0], bound.arguments, arrays)

    def _launch(self, loop, arguments, arrays):
        if not loop.fields:
            return self._launch_grid(loop, arguments, arrays)
        # Past 2**31 - 1 points, run consecutive blocks of whole rows.
        triangle = arguments[loop.bounds[0]]
        for chunk in triangle.chunks(_INT_MAX):
            arguments.update({name: getattr(chunk, field) for name, field in loop.fields.items()})
            self._launch_grid(loop, arguments, arrays)
        return None

    def _launch_grid(self, loop, arguments, arrays):
        grid = [1, 1, 1]
        block = [1, 1, 1]
        # Visit the outer range first, as Python does for an empty row set.
        for axis in reversed(range(len(loop.bounds))):
            name = loop.bounds[axis]
            bound = arguments[name]
            if self._host is None:
                count = operator.index(bound)
            else:
                if not all(-2**31 <= value <= _INT_MAX for value in (bound.start, bound.step)):
                    raise ValueError("@parallel: prange start and step must fit in signed 32-bit integers")
                try:
                    count = len(bound)
                except OverflowError as exc:
                    raise ValueError("@parallel: prange length exceeds the 32-bit limit") from exc
            if count <= 0:
                return
            if count > _INT_MAX:
                raise ValueError(f"@parallel: bound '{name}' exceeds the 32-bit limit {_INT_MAX}")
            arguments[name] = count
            block[axis] = loop.threads
            grid[axis] = min(loop.blocks, (count + loop.threads - 1) // loop.threads)
        loop.kernel = hybridizer.launch(loop.prepare(), *grid, *block, 0, 0,
                                        *arguments.values(), arrays=arrays)
