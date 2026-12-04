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
#include "pycompat.h"

// Was <Python-ast.h>, a public CPython header until 3.9 removed it. The node
// model now lives in hybast.h and is fed from JSON produced by astexport.py,
// so nothing here depends on CPython internals any more. See hybast.h.
#include "hybast.h"

#ifdef _MSC_VER
#pragma warning(pop)
#endif
