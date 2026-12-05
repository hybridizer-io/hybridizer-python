// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

#include "core/ImportPython.h"
#include "ast/hybast.h"

#include "transcoder/InferrenceKind.h"
#include "transcoder/CUDAKernel.h"
#include "core/TargetDialect.h"

#include <string>
#include <map>
#include <stack>
#include <vector>

struct Hybridizer;
struct Disassembler;
struct stringbuffer;

class CUDAKernelWriter
{
	Hybridizer* _hybridizer;
	std::vector<std::string> _statements;

	/// The GPU language the module is written in, the backend's. Never null.
	const TargetDialect* _dialect;

	explicit CUDAKernelWriter(const TargetDialect* dialect);
	~CUDAKernelWriter();

	/// The value bound to a module-level name in the module of the function
	/// being transcoded right now, or null.
	///
	/// There used to be a std::map snapshot here, taken once from the
	/// kernel's module and consulted for every function in the kernel. A
	/// device function written in another module therefore looked its own
	/// callees up in the kernel's module and was refused. KernelGlobals()
	/// already names the right dict -- KernelGlobalsScope pins it per function
	/// -- so a second copy of "where a name resolves" was one copy too many.
	PyObject* GlobalNamed(const char* symbol);

	/// What a device function is called in the generated CUDA, numbered so
	/// that two modules each defining a `scale` do not collide.
	std::string DeviceFunctionName(const char* symbol);

	/// Keyed by the function object, not by its name. Two helper modules may
	/// each define a `scale` and they are two different functions -- keyed by
	/// the name, the first one transcoded answered for both, silently. By
	/// identity, the same function called from two modules is also still one
	/// C++ function rather than two copies of it.
	CUDAGlobalFunction _globalFunction;
	std::map<PyObject*, CUDADeviceFunction*> _kernelFunctions;

	std::vector<CUDADeviceFunction*> _functionsToProcess;
	CUDAFunction* _currentFunction;

	void EnterFunction(CUDAFunction* func);
	void LeaveFunction();

	std::vector<std::string> ProcessStatements(asdl_seq * stmts);
	std::vector<std::string> ProcessStatement(stmt_ty stmt);
	void ProcessGlobalDefinition(stmt_ty functiondef);

	std::string Express(expr_ty expr);

	CUDAFunctionArgs GetArgs(TypeHurd& hurd, arguments_ty args);

	// module for inspection
	static PyObject* INSPECT_GET_SOURCE ;
	// error stack 
	static std::stack<std::string> ERROR_STACK ;

	std::map<std::string, HybType*> _symbols; // need pointer to return char* on name

	// Parameter names per function, read once off its code object. Cached
	// because GetParameterName hands out a const char* the caller keeps using.
	std::map<PyObject*, std::vector<std::string>> _parameterNames;

	/// The device functions, ordered so that a struct comes after any struct
	/// its return type names. See the definition for why that is not optional.
	std::vector<CUDADeviceFunction*> InDeclarationOrder();

	// return a complete cuda module with transcription of an entry point and its dependencies.
	PyObject* GetModule();
	// The parts of GetModule a target with an argument block (Metal) changes,
	// and what both end with.
	void WriteBlockEntry(stringbuffer& buffer);
	void WriteContextParameter(bool more, stringbuffer& buffer);
	PyObject* FinishModule(PyObject* result, stringbuffer& buffer);

	PyObject* GetLambdaCUDA(CUDALambdaFunction* lambda);

public:
	/// utility function - input should be not null and be of Unicode python type
	static std::string TO_STRING(PyObject* unicodetype);

	/// Pops everything ERROR_STACK collected on the way out of a failed
	/// transcode and returns it as one message, newest first. Used by the
	/// module entry points so a failure reaches Python with its breadcrumbs
	/// instead of being swallowed.
	static std::string DrainErrorStack();

	/// Adds one breadcrumb to the same stack, for code outside this class.
	static void PushError(const std::string& message);

	// return module as a PyDict object
	static PyObject* BuildModule(PyObject* entrypoint, const TargetDialect* dialect);

	// return code snippet for lambda
	static PyObject* BuildLambda(PyObject* lambdaobject, const TargetDialect* dialect);

	// [ONGOING] : disassemble source code
	static PyObject* Disassemble(PyObject* function);

	// return symbol typename
	HybType* GetSymbolType(std::string symbol);

	/// The value bound to a module-level name, for the transcoder to fold into
	/// the kernel, or null when the name is not a constant it may read.
	PyObject* GetGlobalValue(const char* symbol);

	// HELPER FUNCTION
	static stmt_ty GetFunctionStatementFromSource(HybArena* arena, const std::string& sourcecode);
	// static expr_ty GetLambdaStatementFromSource(HybArena* arena, const std::string& sourcecode);
	static std::string GetSourceCode(PyObject* function);

	#pragma region Callbacks from Hybridizer

	// Line printer call-back
	void AppendStatement(const char* line);

	// return symbol mapping
	const char* GetSymbolMap(const char* symbol);

	// gets return-type of symbol from the function name and its parameter list
	const char* GetFunctionReturnType(const char* symbol, int argcount, const char** argtypes);

	// name of the index-th positional parameter of a function, or nullptr
	const char* GetParameterName(const char* symbol, int index);

	// infer type from two input types
	const char* InferType(InferrenceKind infer, const char* left, const char* right);

	// Hybridizer informs that there is a return with the given type
	void DefineFunctionReturn(const char* returntype);

	#pragma endregion
};
