// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#pragma once
#include "core/MsvcCompat.h"
#include <exception>
#include <stack>
#include <string>


// Python version : behavior is different between 2.x and 3.x, but there may be more
#ifndef PYTHON_VERSION_MAJOR
#define PYTHON_VERSION_MAJOR 3
#endif

#ifndef PYTHON_VERSION_MINOR
#define PYTHON_VERSION_MINOR 6
#endif

enum HybridPythonResult
{
	SUCCESS = 0,
	NOT_IMPLEMENTED = 0x1,
	UNKNOWN_ATTRIBUTE_TYPE = 0x2,
	UNKNOWN_SYMBOL_TYPE = 0x3,
	GLOBAL_FUNCTION_SHOULD_RETURN_VOID = 0x4,
	UNKNOWN_NAME_CONSTANT = 0x5,
	UNSUPPORTED_COMPARE_OPERATOR = 0x6,
	INVALID_ARGUMENT = 0x7,
	MULTIPLE_RETURN_TYPE = 0x8,
	UNKNOWN_RETURN_TYPE = 0x9,
	MISSING_RETURN_TYPE_ANNOTATION = 0XA,
	NULL_POINTER_EXCEPTION = 0xB,
	ARGUMENT_COUNT_MISMATCH = 0xC,

	MULTIPLE_SYMBOL_TYPES,
	CANNOT_FIND_LAMBDA_POINTER_NAME,
	INTERNAL_ERROR_PROCESSING_LAMBDA,
	CANNOT_GET_SOURCECODE,
	CANNOT_ACCESS_GLOBALS_DICT,
	CANNOT_FIND_TYPE, 
	CANNOT_FIND_TYPE_ANNOTATION,
	UNDEFINED_ATTRIBUTE_TYPE_IN_INTRINSIC,

	// intrinsics
	INTRINSIC_FUNCTION_UNKNOWN_RETURN_TYPE, // return type of intrinsic needs to be specified !

	// disassembler error
	DISASM_VARCOUNT_MISMATCH,
	DISASM_UNCLOSED_BLOCK,
	DISASM_INTERNAL_STACK_ERROR,

	MARSHALLING_ERROR = 0x100000,
};

inline const char* HybridPythonResultName(HybridPythonResult code)
{
	switch (code) {
	case HybridPythonResult::SUCCESS:                    return "success";
	case HybridPythonResult::NOT_IMPLEMENTED:            return "not implemented";
	case HybridPythonResult::UNKNOWN_ATTRIBUTE_TYPE:     return "unknown attribute type";
	case HybridPythonResult::UNKNOWN_SYMBOL_TYPE:        return "unknown symbol type";
	case HybridPythonResult::GLOBAL_FUNCTION_SHOULD_RETURN_VOID:
		return "a kernel must return None";
	case HybridPythonResult::UNKNOWN_NAME_CONSTANT:      return "unknown name constant";
	case HybridPythonResult::UNSUPPORTED_COMPARE_OPERATOR:
		return "unsupported comparison operator";
	case HybridPythonResult::INVALID_ARGUMENT:           return "invalid argument";
	case HybridPythonResult::MULTIPLE_RETURN_TYPE:       return "several return types";
	case HybridPythonResult::UNKNOWN_RETURN_TYPE:        return "unknown return type";
	case HybridPythonResult::MISSING_RETURN_TYPE_ANNOTATION:
		return "missing return type annotation";
	case HybridPythonResult::NULL_POINTER_EXCEPTION:     return "null pointer";
	case HybridPythonResult::ARGUMENT_COUNT_MISMATCH:
		return "wrong number of arguments";
	case HybridPythonResult::CANNOT_GET_SOURCECODE:      return "could not read the source";
	case HybridPythonResult::INTRINSIC_FUNCTION_UNKNOWN_RETURN_TYPE:
		return "an intrinsic needs a return type annotation";
	default:                                             return "error";
	}
}

class PythonException : public std::exception {
private:
	HybridPythonResult _code;
	std::string _message;
public:
	PythonException(HybridPythonResult result)
		: _code(result), _message(HybridPythonResultName(result)) {}

	// The detail is the point. "not implemented" on its own tells whoever hit
	// it nothing about which construct to avoid or to go and write.
	PythonException(HybridPythonResult result, const std::string& detail)
		: _code(result), _message(std::string(HybridPythonResultName(result)) + ": " + detail) {}

	HybridPythonResult code() const { return _code; }

	const char* what() const throw() { return _message.c_str(); }

	// The whole message replaced, code kept: the transcoder writes a user's
	// name back the way the user spelled it on the way out (ReservedNames.h).
	void restate(const std::string& message) { _message = message; }
};

[[noreturn]] inline void ThrowNotImplemented()
{
	throw new PythonException(HybridPythonResult::NOT_IMPLEMENTED);
}

[[noreturn]] inline void ThrowNotImplemented(const std::string& detail)
{
	throw new PythonException(HybridPythonResult::NOT_IMPLEMENTED, detail);
}

#pragma region error stack

// The breadcrumbs a failure collects on its way up: each layer it crosses
// pushes where it was, and the module entry point drains them into the
// Python exception. Was a static member of KernelWriter; it lives here so
// that the runtime (the marshaller) can push to it without including the
// transcoder. One stack for the whole extension, as before: the static of an
// inline function is one object across translation units. Not thread-safe,
// as before either: one module is generated, or one launch marshalled, at a
// time, under the GIL.
inline std::stack<std::string>& ErrorStack()
{
	static std::stack<std::string> stack;
	return stack;
}

/// Adds one breadcrumb.
inline void PushError(const std::string& message)
{
	ErrorStack().push(message);
}

/// Pops everything the stack collected on the way out of a failure and
/// returns it as one message, newest first. Used by the module entry points
/// so a failure reaches Python with its breadcrumbs instead of being
/// swallowed.
inline std::string DrainErrorStack()
{
	std::string trace;
	std::stack<std::string>& stack = ErrorStack();
	while (!stack.empty())
	{
		if (!trace.empty())
			trace += "\n  from: ";
		trace += stack.top();
		stack.pop();
	}
	return trace;
}

#pragma endregion


#pragma region constant strings

#define HYBRID_CUDA_ATTR_NAME "__hybrid_cuda__"
#define HYBRID_CUDA_INTRINSIC_FUNCTION_ATTR_NAME "__hybrid_cuda__intrinsic_function__"
#define HYBRID_CUDA_INTRINSIC_CONSTANT_ATTR_NAME "__hybrid_cuda__intrinsic_constant__"
#define HYBRID_CUDA_INTRINSIC_TYPE_ATTR_NAME "__hybrid_cuda__intrinsic_type__"
#define HYBRID_CUDA_FUNC_ATTR_NAME "__hybrid_cuda__func__"

#pragma endregion