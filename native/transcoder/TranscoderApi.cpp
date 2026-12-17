// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#include "transcoder/TranscoderApi.h"

extern "C" __declspec(dllexport) Transcoder* _cdecl HybridPython_CreateHybridizer(
	void* handle, 
	LinePrinterCallback fdeclcb, // for nested function
	LinePrinterCallback fbodycb, // for nested function
	LinePrinterCallback kernelcb,  // for entry point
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
	ReturnStatementCallback rcb)
{
	Transcoder* res = new Transcoder();
	res->_handle = handle;
	res->_funcDeclPrinterCallback = fdeclcb;
	res->_funcBodyPrinterCallback = fbodycb;
	res->_kernelsPrinterCallback = kernelcb;
	res->_typeNameCallback = tn;
	res->_globalValueCallback = gv;
	res->_indexerTypeCallback = idt;
	res->_symbolMapCallback = sm;
	res->_functionReturnTypeCallback = frt;
	res->_parameterNameCallback = pn;
	res->_attributeTypeCallback = at;
	res->_inferTypeCallback = it;
	res->_attributeSetterTypeCallback = ast;
	res->_defineFunctionReturnCallback = dfr;
	res->_returnStatementCallback = rcb;
	return res;
}

extern "C" __declspec(dllexport) void _cdecl HybridPython_DestroyHybridizer(
	Transcoder* hyb)
{
	delete hyb;
}

extern "C" __declspec(dllexport) HybridPythonResult _cdecl HybridPython_ExpressStatement(
	Transcoder* hyb, stmt_ty statement)
{
	hyb->_hoisted.clear();
	hyb->_blockDepth = 0;
	return hyb->Express(statement, hyb->_kernelsPrinterCallback);
}

extern "C" __declspec(dllexport) std::vector<std::string> _cdecl HybridPython_TakeHoistedDeclarations(
	Transcoder* hyb)
{
	std::vector<std::string> hoisted;
	hoisted.swap(hyb->_hoisted);
	return hoisted;
}

extern "C" __declspec(dllexport) std::string _cdecl HybridPython_ExpressExpression(
	Transcoder* hyb, expr_ty expr, HybType** type)
{
	TypedExpression te = hyb->Express(expr);
	if (type != nullptr)
		*type = te._type;
	return te._value;
}

extern "C" __declspec(dllexport) stmt_ty _cdecl HybridPython_GetStatement(mod_ty mod, int k) {
	return (stmt_ty) mod->v.Module.body->elements[k];
}

extern "C" __declspec(dllexport) void _cdecl HybridPython_EnterFunctionScope(Transcoder* hyb)
{
	hyb->EnterFunctionScope();
}

extern "C" __declspec(dllexport) void _cdecl HybridPython_LeaveFunctionScope(Transcoder* hyb)
{
	hyb->LeaveFunctionScope();
}

extern "C" __declspec(dllexport) void _cdecl HybridPython_DefineSymbol(Transcoder* hyb, std::string symbol, HybType* t)
{
	hyb->DefineSymbol(symbol, t);
}

extern "C" __declspec(dllexport) void _cdecl HybridPython_DefineInput(Transcoder* hyb, std::string symbol)
{
	hyb->DefineInput(symbol);
}

extern "C" __declspec(dllexport) Disassembler* _cdecl HybridPython_CreateDisassembler(PyObject* o)
{
	Disassembler* disasm = new Disassembler(o);
	return disasm;
}

extern "C" __declspec(dllexport) stmt_ty _cdecl HybridPython_DisassemblerProcess(Disassembler* disasm)
{
	disasm->Process();
	return disasm->GetFunctionDeclStatement();
}

extern "C" __declspec(dllexport) void _cdecl HybridPython_DestroyDisassembler(Disassembler* disasm)
{
	delete disasm;
}
