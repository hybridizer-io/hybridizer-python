// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// Trick to enable compilation in debug with Python referenced in release
// Enable debug just my module and build within VS...

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4008)
#endif

#ifdef Yield
#undef Yield
#endif

#include <Python.h>

// Replacements for the private / removed CPython entry points this extension
// was written against (_PyLong_AsInt, _PyUnicode_FromASCII, PyEval_CallObject).
#include "core/PythonCompat.h"

// Was also where <Python-ast.h> came in, a public CPython header until 3.9
// removed it. The node model now lives in ast/HybAst.h, fed from JSON produced
// by hybridizer_ast.py; the files that use it include it themselves, so that
// core/ depends on nothing of ast/.

#ifdef _MSC_VER
#pragma warning(pop)
#endif
