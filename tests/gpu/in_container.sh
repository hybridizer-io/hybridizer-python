#!/bin/bash
# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
# Builds the extension and runs the end-to-end GPU check.
#
#   ./tests/gpu/in_container.sh                  # uses python3
#   ./tests/gpu/in_container.sh python3.12       # or any interpreter with dev headers
#   ./tests/gpu/in_container.sh python3 --dump   # also print the generated CUDA
#   ./tests/gpu/in_container.sh --coverage       # the language coverage matrix instead
#
# Needs a CUDA device, the driver, and the CUDA toolkit (nvrtc + the driver
# API). Point CUDA_PATH at the toolkit if it is not in one of the usual
# places. Unlike tests/native/ast_roundtrip.sh, this one cannot run without hardware.
#
# A container is the easiest way to get the toolkit without installing it:
#
#   docker run --rm --gpus all -v "$PWD":/work -w /work \
#       nvidia/cuda:12.6.0-devel-ubuntu24.04 \
#       bash -c 'apt-get update -qq && apt-get install -y -qq \
#                python3-dev python3-numpy python3-setuptools g++ && \
#                cd /work && ./tests/gpu/in_container.sh'

set -u

SCRIPT=gpu_endtoend.py
ARGS=()
PY=python3
for arg in "$@"; do
    case "$arg" in
        --coverage) SCRIPT=coverage.py ;;
        -*)         ARGS+=("$arg") ;;
        *)          PY="$arg" ;;
    esac
done

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(dirname "$(dirname "$HERE")")"

if ! command -v "$PY" >/dev/null 2>&1; then
    echo "no such interpreter: $PY" >&2
    exit 2
fi

cd "$SRC" || exit 2

echo "building the extension against $("$PY" -V 2>&1)"
"$PY" setup.py build_ext --inplace || exit 1
echo

PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/$SCRIPT" ${ARGS[@]+"${ARGS[@]}"}
