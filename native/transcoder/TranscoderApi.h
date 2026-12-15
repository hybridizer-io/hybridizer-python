// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#pragma once

#include "core/Python.h"
#include "ast/HybAst.h"
#include "transcoder/HybType.h"
#include "transcoder/Transcoder.h"
#include "transcoder/Disassembler.h"

// The entry points KernelWriter uses to drive the Transcoder. They used to
// be hand-copied into KernelWriter.cpp as opaque declarations, and the copy
// drifted: it omitted the indexer callback, so being extern "C" in another
// translation unit, nothing diagnosed the mismatch and every callback from the
// eighth onwards was silently shifted by one. Declaring them once, here, is
// what lets the compiler check them -- which is also why CreateHybridizer now
// takes its callbacks typed rather than as void*.
//
// Directive: do not re-declare any of these at a call site. Add to this header.

extern "C" __declspec(dllexport) Transcoder* _cdecl HybridPython_CreateHybridizer(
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

extern "C" __declspec(dllexport) void _cdecl HybridPython_DestroyHybridizer(Transcoder* hyb);

extern "C" __declspec(dllexport) HybridPythonResult _cdecl HybridPython_ExpressStatement(
	Transcoder* hyb, stmt_ty statement);

/// The declarations of the locals the statement just expressed binds inside
/// an if, for or while body, which go ahead of its lines (see
/// Transcoder::BindLocal); cleared as they are taken.
extern "C" __declspec(dllexport) std::vector<std::string> _cdecl HybridPython_TakeHoistedDeclarations(
	Transcoder* hyb);

extern "C" __declspec(dllexport) stmt_ty _cdecl HybridPython_GetStatement(mod_ty mod, int k);

/// Expresses one expression as C++ and reports the type it came out as.
/// Used for default argument values, which the writer has to put in a
/// signature and must not format itself.
extern "C" __declspec(dllexport) std::string _cdecl HybridPython_ExpressExpression(
	Transcoder* hyb, expr_ty expr, HybType** type);

extern "C" __declspec(dllexport) void _cdecl HybridPython_EnterFunctionScope(Transcoder* hyb);
extern "C" __declspec(dllexport) void _cdecl HybridPython_LeaveFunctionScope(Transcoder* hyb);
extern "C" __declspec(dllexport) void _cdecl HybridPython_DefineSymbol(Transcoder* hyb, std::string symbol, HybType* t);
/// The parameter just defined is annotated In: a store into it is refused.
extern "C" __declspec(dllexport) void _cdecl HybridPython_DefineInput(Transcoder* hyb, std::string symbol);

extern "C" __declspec(dllexport) Disassembler* _cdecl HybridPython_CreateDisassembler(PyObject* o);
extern "C" __declspec(dllexport) stmt_ty _cdecl HybridPython_DisassemblerProcess(Disassembler* disasm);
extern "C" __declspec(dllexport) void _cdecl HybridPython_DestroyDisassembler(Disassembler* disasm);
