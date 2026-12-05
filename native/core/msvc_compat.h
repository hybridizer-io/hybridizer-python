// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// Portability shim: neutralize MSVC-only spellings on other toolchains.
//
// This file exists so the transcoder sources themselves stay untouched; every
// MSVC-ism in PythonCAPI is absorbed here (30 _cdecl, 22 __declspec, 31
// __FUNCTION__ concatenations as of this writing).

#ifndef _MSC_VER

#include <string>

// Calling-convention keywords. On the targets we care about (arm64, x86-64 ELF
// and Mach-O) there is a single convention, so these simply vanish.
#  ifndef _cdecl
#    define _cdecl
#  endif
#  ifndef __declspec
#    define __declspec(x)
#  endif

// MSVC's __FUNCTION__ is a string *literal*, which is why the codebase writes
// ERROR_STACK.push("message " __FUNCTION__). Clang and GCC make it a variable
// instead, so literal concatenation is a syntax error. Splicing a std::string
// in keeps both halves of the diagnostic rather than throwing the function name
// away. Every use in this project is such a concatenation -- verified -- so the
// substitution is safe here.
//
// Directive: if you ever use __FUNCTION__ outside a string concatenation in
// this project, introduce a named macro instead of extending this hack.
#  undef __FUNCTION__
#  define __FUNCTION__ +std::string(__func__)

#endif  // !_MSC_VER
