// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#pragma once

#include "core/ImportPython.h"
#include "ast/hybast.h"
#include "transcoder/HybType.h"
#include "transcoder/Hybridizer.h"

// The entry points CUDAKernelWriter uses to drive the Hybridizer. They used to
// be hand-copied into CUDAKernelWriter.cpp as opaque declarations, and the copy
// drifted: it omitted the indexer callback, so being extern "C" in another
// translation unit, nothing diagnosed the mismatch and every callback from the
// eighth onwards was silently shifted by one. Declaring them once, here, is
// what lets the compiler check them -- which is also why CreateHybridizer now
// takes its callbacks typed rather than as void*.
//
// Directive: do not re-declare any of these at a call site. Add to this header.

extern "C" __declspec(dllexport) Hybridizer* _cdecl HybridPython_CreateHybridizer(
	void* handle,
	LinePrinterCallback fdeclcb,
	LinePrinterCallback fbodycb,
	LinePrinterCallback kernelcb,
	TypeNameCallback tn,
	GlobalValueCallback gv,
	SymbolMapCallback sm,
	FunctionReturnTypeCallback frt,
	ParameterNameCallback pn,
	IndexerTypeCallback idt,
	AttributeTypeCallback at,
	InferTypeCallback it,
	AttributeSetterTypeCallback ast,
	DefineFunctionReturnCallback dfr,
	ReturnStatementCallback rcb);

extern "C" __declspec(dllexport) void _cdecl HybridPython_DestroyHybridizer(Hybridizer* hyb);

extern "C" __declspec(dllexport) HybridPythonResult _cdecl HybridPython_ExpressStatement(
	Hybridizer* hyb, stmt_ty statement);

extern "C" __declspec(dllexport) stmt_ty _cdecl HybridPython_GetStatement(mod_ty mod, int k);

/// Expresses one expression as C++ and reports the type it came out as.
/// Used for default argument values, which the writer has to put in a
/// signature and must not format itself.
extern "C" __declspec(dllexport) std::string _cdecl HybridPython_ExpressExpression(
	Hybridizer* hyb, expr_ty expr, HybType** type);

extern "C" __declspec(dllexport) void _cdecl HybridPython_EnterFunctionScope(Hybridizer* hyb);
extern "C" __declspec(dllexport) void _cdecl HybridPython_LeaveFunctionScope(Hybridizer* hyb);
extern "C" __declspec(dllexport) void _cdecl HybridPython_DefineSymbol(Hybridizer* hyb, std::string symbol, HybType* t);

extern "C" __declspec(dllexport) Disassembler* _cdecl HybridPython_CreateDisassembler(PyObject* o);
extern "C" __declspec(dllexport) stmt_ty _cdecl HybridPython_DisassemblerProcess(Disassembler* disasm);
extern "C" __declspec(dllexport) void _cdecl HybridPython_DestroyDisassembler(Disassembler* disasm);
