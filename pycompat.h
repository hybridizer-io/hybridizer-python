// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// pycompat.h -- the handful of CPython APIs this extension used that were
// private or have since been renamed/removed.
//
// Distinct from Transcoder/msvc_compat.h on purpose: that one absorbs toolchain
// differences, this one absorbs CPython version drift. Both exist so the
// transcoder sources carry no version conditionals of their own.

#pragma once

#include <Python.h>

// PyLong_AsInt became public API in 3.13; the private _PyLong_AsInt it was
// promoted from is gone in 3.14.
static inline int HybPy_LongAsInt(PyObject *o)
{
#if PY_VERSION_HEX >= 0x030D0000
    return PyLong_AsInt(o);
#else
    return _PyLong_AsInt(o);
#endif
}

// _PyUnicode_FromASCII was never public and was removed in 3.14.
// PyUnicode_DecodeASCII is the documented equivalent and has always existed.
static inline PyObject *HybPy_UnicodeFromASCII(const char *s, Py_ssize_t n)
{
    return PyUnicode_DecodeASCII(s, n, nullptr);
}

// PyEval_CallObject was deprecated in 3.9 and removed in 3.13.
#define HybPy_CallObject(callable, args) PyObject_CallObject((callable), (args))
