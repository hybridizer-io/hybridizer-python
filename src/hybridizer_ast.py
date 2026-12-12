# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#
# hybridizer_ast -- exports a Python AST as the JSON that HybAst.cpp reads.
#
# A top-level module beside the hybridizer package, not inside it, for two
# reasons. The C++ reader imports it by this name (HybAst.cpp,
# PyImport_ImportModule("hybridizer_ast")). And the AST round trip
# (tests/native/ast_roundtrip.sh) runs the front half of the pipeline --
# source to JSON to C++ AST -- in an interpreter it embeds, with no extension
# built: a submodule cannot be imported without running the package __init__,
# and that __init__ loads the extension binary. The binary no longer needs a
# GPU toolkit to load, which is what this comment used to say; it does still
# have to have been built.
#
# This module is the single place where CPython version drift is absorbed. The
# C++ transcoder speaks the 3.7 AST vocabulary (Num / Str / NameConstant /
# Index / ExtSlice), which modern CPython no longer produces, so the down
# conversion happens here:
#
#   ast.Constant      -> Num | Str | Bytes | NameConstant | Ellipsis
#   Subscript.slice    -> wrapped back into Index | Slice | ExtSlice
#   arguments          -> posonlyargs folded into args (3.7 had no posonly)
#
# Directive: when a future CPython changes the AST again, fix it here. Do not
# push the change into HybAst.h -- that shape is the transcoder's contract and
# 3900 lines of C++ depend on it.

import ast
import json
import math
import textwrap

__all__ = ["dump_source", "dump_function", "export_source", "export_function"]


# --------------------------------------------------------------------------
# Constant payloads
#
# Tagged so the C++ side can rebuild a real PyObject: the transcoder reads
# these with PyLong_* / PyFloat_* / PyUnicode_* and needs the exact type.
# Integers travel as decimal strings so arbitrary precision survives JSON.
# --------------------------------------------------------------------------


def _float(value):
    """A float as JSON can carry it: itself, or "inf", "-inf", "nan".

    JSON has no number for those three. json.dumps writes Infinity and NaN
    anyway, which is not JSON, and the reader's parser refused the whole tree
    for it -- so a kernel containing 1e999, which Python reads as inf, could
    not be transcoded at all. They travel as the strings float() itself reads.
    """
    return value if math.isfinite(value) else repr(value)


def _constant(value):
    if value is None:
        return {"_t": "none"}
    if value is Ellipsis:
        return {"_t": "ellipsis"}
    # bool before int: isinstance(True, int) is True.
    if isinstance(value, bool):
        return {"_t": "bool", "v": value}
    if isinstance(value, int):
        return {"_t": "int", "v": str(value)}
    if isinstance(value, float):
        return {"_t": "float", "v": _float(value)}
    if isinstance(value, complex):
        return {"_t": "complex", "re": _float(value.real), "im": _float(value.imag)}
    if isinstance(value, str):
        return {"_t": "str", "v": value}
    if isinstance(value, bytes):
        # One code point per byte; the reader folds it back to raw bytes.
        return {"_t": "bytes", "v": value.decode("latin-1")}
    raise TypeError(
        "hybridizer_ast: unsupported constant of type %r" % type(value).__name__
    )


def _constant_node_kind(value):
    """Which pre-3.8 node kind a Constant would have been."""
    if value is Ellipsis:
        return "Ellipsis"
    if value is None or isinstance(value, bool):
        return "NameConstant"
    if isinstance(value, (int, float, complex)):
        return "Num"
    if isinstance(value, str):
        return "Str"
    if isinstance(value, bytes):
        return "Bytes"
    raise TypeError(
        "hybridizer_ast: unsupported constant of type %r" % type(value).__name__
    )


_CONSTANT_PAYLOAD_FIELD = {
    "Num": "n",
    "Str": "s",
    "Bytes": "s",
    "NameConstant": "value",
    "Ellipsis": None,
}


# --------------------------------------------------------------------------
# Walker
# --------------------------------------------------------------------------

_POSITION_FIELDS = ("lineno", "col_offset", "end_lineno", "end_col_offset")

# Enum-ish nodes that the schema carries as bare strings.
_ENUM_BASES = (ast.operator, ast.boolop, ast.unaryop, ast.cmpop, ast.expr_context)

# Fields that exist in modern CPython but have no place in the 3.7 schema.
_DROPPED_FIELDS = frozenset({"type_ignores", "type_comment", "type_params"})


def _convert(node):
    if node is None:
        return None
    if isinstance(node, list):
        return [_convert(item) for item in node]
    if isinstance(node, _ENUM_BASES):
        return type(node).__name__
    if isinstance(node, (str, int, float, bool)):
        return node
    if not isinstance(node, ast.AST):
        raise TypeError("hybridizer_ast: cannot convert %r" % type(node).__name__)

    kind = type(node).__name__

    if kind == "Constant":
        return _constant_expr(node)
    if kind == "Subscript":
        return _subscript(node)
    if kind == "arguments":
        return _arguments(node)

    out = {"_kind": kind}
    for field in node._fields:
        if field in _DROPPED_FIELDS:
            continue
        out[field] = _convert(getattr(node, field, None))
    _attach_position(node, out)
    return out


def _attach_position(node, out):
    for field in _POSITION_FIELDS:
        value = getattr(node, field, None)
        if value is not None:
            out[field] = value


def _constant_expr(node):
    """ast.Constant -> the pre-3.8 node the transcoder knows how to read."""
    kind = _constant_node_kind(node.value)
    out = {"_kind": kind}
    payload_field = _CONSTANT_PAYLOAD_FIELD[kind]
    if payload_field is not None:
        out[payload_field] = _constant(node.value)
    _attach_position(node, out)
    return out


def _slice_of(node):
    """Rebuild a 3.7 slice_ty node from whatever 3.9+ put in Subscript.slice.

    Before 3.9 a subscript index was wrapped in ast.Index and a multi-axis
    subscript in ast.ExtSlice. Both were deleted; a plain expression (or a
    Tuple of them) now sits there directly.
    """
    if node is None:
        return None

    kind = type(node).__name__

    # ast.Index / ast.ExtSlice still exist as deprecated shims on 3.9-3.11.
    if kind == "Index":
        return {"_kind": "Index", "value": _convert(node.value)}
    if kind == "ExtSlice":
        return {"_kind": "ExtSlice", "dims": [_slice_of(d) for d in node.dims]}

    if kind == "Slice":
        return {
            "_kind": "Slice",
            "lower": _convert(node.lower),
            "upper": _convert(node.upper),
            "step": _convert(node.step),
        }

    # A tuple holding at least one slice is what used to be an ExtSlice.
    if kind == "Tuple" and any(isinstance(e, ast.Slice) for e in node.elts):
        return {"_kind": "ExtSlice", "dims": [_slice_of(e) for e in node.elts]}

    return {"_kind": "Index", "value": _convert(node)}


def _subscript(node):
    out = {
        "_kind": "Subscript",
        "value": _convert(node.value),
        "slice": _slice_of(node.slice),
        "ctx": _convert(node.ctx),
    }
    _attach_position(node, out)
    return out


def _arguments(node):
    # 3.8 added positional-only parameters. The 3.7 schema has no slot for
    # them, and for transcoding purposes they are ordinary positionals.
    posonly = getattr(node, "posonlyargs", None) or []
    return {
        "args": [_convert(a) for a in list(posonly) + list(node.args)],
        "vararg": _convert(node.vararg),
        "kwonlyargs": [_convert(a) for a in node.kwonlyargs],
        "kw_defaults": [_convert(d) for d in node.kw_defaults],
        "kwarg": _convert(node.kwarg),
        "defaults": [_convert(d) for d in node.defaults],
    }


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------


def export_source(source):
    """Parse `source` and return the schema as a plain dict."""
    tree = ast.parse(textwrap.dedent(source))
    return _convert(tree)


def dump_source(source):
    """Parse `source` and return the schema as JSON text.

    This is the function HybAst.cpp calls (HybAst_ParseSource).

    allow_nan=False so that a non-finite number nobody routed through _float
    is an error raised here, by name, rather than text the reader cannot
    parse.
    """
    return json.dumps(export_source(source), allow_nan=False)


def export_function(func):
    import inspect

    return export_source(inspect.getsource(func))


def dump_function(func):
    return json.dumps(export_function(func), allow_nan=False)


if __name__ == "__main__":
    import sys

    text = sys.stdin.read() if len(sys.argv) < 2 else open(sys.argv[1]).read()
    print(json.dumps(export_source(text), indent=2))
