#!/bin/bash
# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
# Builds and runs the hybast round-trip test against a given interpreter.
#
#   ./tests/native/ast_roundtrip.sh               # uses python3
#   ./tests/native/ast_roundtrip.sh python3.14    # or any interpreter with dev headers
#
# Needs no CUDA toolkit: this covers Python -> JSON -> C++ AST only.

set -u

PY="${1:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(dirname "$(dirname "$HERE")")"

if ! command -v "$PY" >/dev/null 2>&1; then
    echo "no such interpreter: $PY" >&2
    exit 2
fi

INCLUDE=$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["include"])')
LIBDIR=$("$PY" -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))')
VERSION=$("$PY" -c 'import sysconfig;print(sysconfig.get_config_var("VERSION"))')
# Relocatable builds (uv, python-build-standalone) have no usable prefix
# compiled in, so an embedding host has to be told where the stdlib is or
# Py_Initialize dies on "No module named 'encodings'".
PREFIX=$("$PY" -c 'import sys;print(sys.base_prefix)')

if [ ! -f "$INCLUDE/Python.h" ]; then
    echo "no Python.h under $INCLUDE -- this interpreter has no dev headers" >&2
    exit 2
fi

OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

echo "building against $("$PY" -V 2>&1)"

${CXX:-c++} -std=c++14 -g -O0 \
    -I"$SRC/native" -I"$SRC/third_party" -I"$INCLUDE" \
    "$HERE/ast_roundtrip.cpp" "$SRC/native/ast/HybAst.cpp" \
    -L"$LIBDIR" -lpython"$VERSION" \
    -Wl,-rpath,"$LIBDIR" \
    -o "$OUT/ast_roundtrip" || exit 1

echo
PYTHONHOME="$PREFIX" "$OUT/ast_roundtrip" "$SRC/src"
