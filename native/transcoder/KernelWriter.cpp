// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#include "transcoder/KernelWriter.h"

// <pyarena.h> was removed from the public CPython headers in 3.10. Our own
// HybArena is declared in ast/HybAst.h (pulled in via KernelWriter.h) with the
// same contract, so this include is gone rather than redirected to an
// internal one.

#include "core/Errors.h"

// The Transcoder entry points are declared once, in TranscoderApi.h, and
// included rather than copied. The copy that used to live here is what let the
// callback list drift out of step with the definition.
#include "transcoder/TranscoderApi.h"
#include "transcoder/ReservedNames.h"

PyObject* KernelWriter::INSPECT_GET_SOURCE = nullptr;

// Every raise and assert in the module being generated, in the order the
// transcoder met them. The device reports one by its position here plus one,
// and GetModule hands the list to Python as "raises" so that the launcher can
// turn the number back into the exception: its type, its message, and where
// it was written.
//
// Static for the reason the error stack is (core/Errors.h): the transcoder reaches the writer
// through C callbacks, and one module is generated at a time, under the GIL.
struct RaiseRecord
{
	std::string type;
	std::string message;
	std::string function;
	std::string file;
	int line;
};

static std::vector<RaiseRecord> sg_raises;
static std::string sg_raiseFunction;
static std::string sg_raiseFile;
static int sg_raiseFirstLine = 1;

// Which function the statements about to be transcoded belong to. Each is
// parsed from its own source, so the line the transcoder sees counts from the
// function's first line and not from the top of its file.
static void SetRaiseContext(PyObject* function)
{
	sg_raiseFunction = "?";
	sg_raiseFile = "?";
	sg_raiseFirstLine = 1;
	if (function == nullptr)
		return;

	PyObject* name = PyObject_GetAttrString(function, "__name__");
	if ((name != nullptr) && PyUnicode_Check(name))
		sg_raiseFunction = KernelWriter::TO_STRING(name);
	Py_XDECREF(name);

	PyObject* code = PyObject_GetAttrString(function, "__code__");
	if (code != nullptr)
	{
		PyObject* file = PyObject_GetAttrString(code, "co_filename");
		if ((file != nullptr) && PyUnicode_Check(file))
			sg_raiseFile = KernelWriter::TO_STRING(file);
		Py_XDECREF(file);
		PyObject* first = PyObject_GetAttrString(code, "co_firstlineno");
		if ((first != nullptr) && PyLong_Check(first))
			sg_raiseFirstLine = (int)PyLong_AsLong(first);
		Py_XDECREF(first);
		Py_DECREF(code);
	}
	PyErr_Clear();
}

int HybridPython_RegisterRaise(const char* type, const char* message, int lineno)
{
	RaiseRecord record;
	record.type = type;
	record.message = message;
	record.function = sg_raiseFunction;
	record.file = sg_raiseFile;
	record.line = sg_raiseFirstLine + ((lineno > 0) ? (lineno - 1) : 0);
	sg_raises.push_back(record);
	return (int)sg_raises.size();
}

std::string KernelWriter::TO_STRING(PyObject* str)
{
	if (nullptr == str)
	{
		PushError("Null in " __FUNCTION__);
		throw HybridPythonResult::NULL_POINTER_EXCEPTION;
	}
	if (PyUnicode_Check(str) == 0)
	{
		PushError("Not a string type in " __FUNCTION__);
		throw 1;
	}
	std::string sourcestr = "";
	// PyUnicode_1BYTE_DATA hands back latin-1, not UTF-8, and only for a
	// string CPython happens to be storing compactly: anything else --
	// one accented character in a comment was enough -- was rejected as an
	// "Invalid string type", and a latin-1 byte that did get through was
	// then handed to PyObject_CallMethod's "s" format, which decodes UTF-8,
	// so it failed on the Python side instead. This is the public API for
	// the job and it works on every representation.
	Py_ssize_t utf8size = 0;
	const char* utf8 = PyUnicode_AsUTF8AndSize(str, &utf8size);
	if (utf8 == nullptr)
	{
		PyErr_Clear();
		PushError("Could not encode string as UTF-8 in " __FUNCTION__);
		throw 1;
	}
	sourcestr.assign(utf8, (size_t)utf8size);
	return sourcestr;
}

std::string KernelWriter::GetSourceCode(PyObject* function)
{
	if (nullptr == function)
	{
		PushError("nullpointer in " __FUNCTION__);
		throw 1;
	}
	if (0 == PyFunction_Check(function))
	{
		PushError("Expected a function object in " __FUNCTION__);
		throw 1;
	}

	if (nullptr == INSPECT_GET_SOURCE)
	{
		// Was PyImport_AddModule, which does NOT import: it returns the module
		// only if something already put it in sys.modules, and otherwise
		// creates an empty one. getsource was then missing, INSPECT_GET_SOURCE
		// stayed null and the call below segfaulted. It appeared to work only
		// because the host had imported inspect first -- which is exactly what
		// notebooks/samples/mandelbrot.ipynb does in its second cell.
		PyObject* inspect = PyImport_ImportModule("inspect");
		if (inspect == nullptr)
		{
			PyErr_Clear();
			PushError("could not import the inspect module in " __FUNCTION__);
			throw HybridPythonResult::CANNOT_GET_SOURCECODE;
		}

		PyObject* getsource = PyObject_GetAttrString(inspect, "getsource");
		Py_DECREF(inspect);
		if (getsource == nullptr)
		{
			PyErr_Clear();
			PushError("inspect has no getsource in " __FUNCTION__);
			throw HybridPythonResult::CANNOT_GET_SOURCECODE;
		}

		// Held for the process lifetime on purpose; this is a strong reference
		// now, where the old code cached a borrowed one.
		INSPECT_GET_SOURCE = getsource;
	}

	PyObject* arglist = Py_BuildValue("(O)", function);

	PyObject* source = HybPy_CallObject(INSPECT_GET_SOURCE, arglist);
	
	if (source == nullptr)
	{
		PushError("inspect.getsource returned null !");
		throw HybridPythonResult::CANNOT_GET_SOURCECODE;
	}

	return TO_STRING(source);
}

// get statements from source code
stmt_ty KernelWriter::GetFunctionStatementFromSource(HybArena* arena, const std::string& sourcecode)
{
	// Was PyParser_ASTFromString, removed from CPython in 3.10. The parse now
	// happens in Python (ast.parse) and comes back as JSON; see HybAst.h.
	mod_ty m = HybAst_ParseSource(arena, sourcecode.c_str());
	if (m == nullptr)
		ThrowNotImplemented();
	asdl_seq * statements = nullptr;

	switch (m->kind)
	{
	case _mod_kind::Module_kind:
		statements = m->v.Module.body; break;
	case _mod_kind::Interactive_kind:
		statements = m->v.Interactive.body; break;
	case _mod_kind::Suite_kind:
		statements = m->v.Suite.body; break;
	default:
		PushError("Invalid code snippet kind in " __FUNCTION__);
		throw 1;
	}

	// verify that it is only one statement which is a function def
	if (statements->size != 1)
	{
		PushError("Build kernel called with source code which is not a single function def in " __FUNCTION__);
		throw 1;
	}
	stmt_ty stmt = (stmt_ty)statements->elements[0];
	if (stmt->kind != _stmt_kind::FunctionDef_kind)
	{
		PushError("Build kernel called with source code which is not a function definition in " __FUNCTION__);
		throw 1;
	}

	return stmt;
}

#include "core/Errors.h"

#if 0
// get statements from source code
expr_ty KernelWriter::GetLambdaStatementFromSource(HybArena* arena, const std::string& sourcecode)
{
	mod_ty m = PyParser_ASTFromString(sourcecode.c_str(), "@source@.py", Py_file_input, nullptr, arena);
	if (m == nullptr)
	{
		PushError("Could not parse code snippet kind in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}

	asdl_seq * statements = nullptr;

	switch (m->kind)
	{
	case _mod_kind::Module_kind:
		statements = m->v.Module.body; break;
	case _mod_kind::Interactive_kind:
		statements = m->v.Interactive.body; break;
	case _mod_kind::Suite_kind:
		statements = m->v.Suite.body; break;
	default:
		PushError("Invalid code snippet kind in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}

	// verify that it is only one statement which is a function def
	if (statements->size != 1)
	{
		PushError("Build kernel called with source code which is not a single function def in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	stmt_ty stmt = (stmt_ty)statements->elements[0];
	if (stmt->kind == _stmt_kind::Assign_kind)
	{
		if (stmt->v.Assign.targets->size != 1)
		{
			PushError("Several targets on lambda construction not supported in " __FUNCTION__);
			throw HybridPythonResult::NOT_IMPLEMENTED;
		}
		return (expr_ty)(stmt->v.Assign.value);
	}
	else
	{
		PushError("lambda declaration use-case not supported in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}

	return nullptr;
}
#endif

// TODO : HANDLE borrowed reference and new reference properly !
#include "core/Errors.h"

void KernelWriter::EnterFunction(KernelFunction* func)
{
	_currentFunction = func;
	HybridPython_EnterFunctionScope(_hybridizer);
}

void KernelWriter::LeaveFunction()
{
	_currentFunction = nullptr;
	HybridPython_LeaveFunctionScope(_hybridizer);
}

std::string JSONSerialize(stmt_ty statement);

PyObject* KernelWriter::Disassemble(PyObject* function)
{
	PyObject* result = PyDict_New();

	{
		try
		{
			PyObject* code = PyObject_GetAttrString(function, "__code__");
			Disassembler* disasm = HybridPython_CreateDisassembler(code);
			stmt_ty func = HybridPython_DisassemblerProcess(disasm);
			std::string res = JSONSerialize(func);

			HybridPython_DestroyDisassembler(disasm);
			PyDict_SetItemString(result, "hybrid", HybPy_UnicodeFromASCII(res.c_str(), res.length()));
		}
		catch (HybridPythonResult)
		{ 
			PyErr_Clear();
			PyDict_SetItemString(result, "hybrid", HybPy_UnicodeFromASCII("<EXCEPTION>", ::strlen("<EXCEPTION>")));
		}
	}

	{
		try
		{
			// get source code
			std::string sourcecode = GetSourceCode(function);

			// create py arena and process source code
			HybArena* arena = HybArena_New();

			stmt_ty func = GetFunctionStatementFromSource(arena, sourcecode);
			std::string res = JSONSerialize(func);

			HybArena_Free(arena);
			PyDict_SetItemString(result, "inspect", HybPy_UnicodeFromASCII(res.c_str(), res.length()));
		}
		catch (HybridPythonResult)
		{
			PyErr_Clear();
			PyDict_SetItemString(result, "inspect", HybPy_UnicodeFromASCII("<EXCEPTION>", ::strlen("<EXCEPTION>")));
		}
	}

	return result;
}

// A module-level name, looked up in the module of the function being
// transcoded right now.
//
// This replaces a snapshot. GetGlobals used to copy the kernel's module dict
// into a std::map once, and every lookup for every function in the kernel went
// to that copy -- so `from helpers import ring`, where ring calls something
// only helpers imports, could not resolve: the callee was looked for in the
// kernel's module, where it is not. KernelGlobalsScope already pins the right
// dict per function, so asking it is one source of truth instead of two.
//
// Borrowed, like everything PyDict_GetItemString answers. The dict belongs to
// the module and outlives the transcode.
PyObject* KernelWriter::GlobalNamed(const char* symbol)
{
	if (symbol == nullptr)
		return nullptr;
	PyObject* globals = KernelGlobals();
	if ((globals == nullptr) || !PyDict_Check(globals))
		return nullptr;
	PyObject* value = PyDict_GetItemString(globals, symbol);
	if (value == nullptr)
		PyErr_Clear();   // a missing key is not an error here
	return value;
}

// What a device function is called in the generated CUDA. Numbered, because
// two modules may each define a `scale` and they are two different functions
// -- the name alone used to be the key, so the first one transcoded answered
// for both, silently.
std::string KernelWriter::DeviceFunctionName(const char* symbol)
{
	return "__devicefunction_" + std::to_string(_kernelFunctions.size()) +
		"_" + std::string(symbol);
}

// The parameters, into the scope the body is about to be read in, with the
// ones annotated In marked so that a store into them is refused.
//
// Only the kernel's own were ever defined there; a device function's were
// found through the writer's lookup, which the hybridizer asks after the
// module's globals. So a module-level name spelled like a parameter won: a
// number was folded in over the argument, silently, and anything else refused
// the kernel.
static void DefineParameters(Transcoder* hyb, const FunctionArgs& args)
{
	for (int a = 0; a < args.size(); ++a)
	{
		HybridPython_DefineSymbol(hyb, args.args[a].name, args.args[a].declared);
		if (args.args[a].direction == ParameterDirection::In)
			HybridPython_DefineInput(hyb, args.args[a].name);
	}
}

PyObject* KernelWriter::BuildLambda(PyObject* lambda, const TargetDialect* dialect)
{
	PyObject* result = nullptr;
	KernelWriter* kw = nullptr;
	Disassembler* disasm = nullptr;
	// The user's names the target reserves, as they are renamed; see
	// ReservedNames.h. What a failure says is spelled back with them.
	std::set<std::string> renamed;

	try
	{
		PyObject* code = PyObject_GetAttrString(lambda, "__code__");
		disasm = HybridPython_CreateDisassembler(code);
		// lambda is actually a function, with a return statement
		stmt_ty stmt = HybridPython_DisassemblerProcess(disasm);
		RenameReservedNames(stmt, dialect, false, &renamed);
		/*
		// get source code
		std::string sourcecode = GetSourceCode(lambda);

		// create py arena and process source code
		arena = HybArena_New();
		
		expr_ty expr = GetLambdaStatementFromSource(arena, sourcecode);
		if (expr->kind != _expr_kind::Lambda_kind)
		{
			throw HybridPythonResult::NOT_IMPLEMENTED;
		}
		*/

		if (dialect->contextParameter != nullptr)
		{
			// A lambda argument is a pointer to device code, which the target
			// does not have -- and through which no thread context could pass.
			PushError(std::string("a lambda passed to launch on the ") + dialect->name +
				" target: it has no function pointers; call a device function instead");
			throw HybridPythonResult::NOT_IMPLEMENTED;
		}

		char name[64];
		::snprintf(name, 64, "lambda_%p", lambda);

		LambdaFunction* func = new LambdaFunction();
		func->setname(name);
		func->lambda = lambda; // this is not a function, it is a lambda...
		func->returntype = HybType::getthing();

		kw = new KernelWriter(dialect);
		kw->EnterFunction(func);

		func->args = kw->GetArgs(func->hurd, stmt->v.FunctionDef.args);
		DefineParameters(kw->_hybridizer, func->args);

		// build a fake return statement
		// https://stackoverflow.com/questions/862412/is-it-possible-to-have-multiple-statements-in-a-python-lambda-expression
		if (stmt->v.FunctionDef.body->size != 1)
			throw HybridPythonResult::NOT_IMPLEMENTED;
		func->statements = kw->ProcessStatement((stmt_ty)(stmt->v.FunctionDef.body->elements[0]));

		kw->LeaveFunction();

		// process all the device functions -- NOTE: size of _functionsToProcess may change within the loop
		for (int k = 0; k < kw->_functionsToProcess.size(); ++k)
		{
			DeviceFunction* func = kw->_functionsToProcess[k];
			// Its own module, not the kernel's. KernelGlobalsScope pins the
			// kernel's globals for the whole of processfunction, and a device
			// function imported from elsewhere -- `from helpers import hypot2`
			// -- has its own, which nobody pinned: its body then resolved
			// against the kernel's module, so a helper that imports math while
			// the kernel does not was refused with a bare UNKNOWN_SYMBOL_TYPE.
			// The scope lives for this iteration and restores what was pinned,
			// so each function is transcoded against the module it was written
			// in.
			KernelGlobalsScope funcscope(func->function);
			SetRaiseContext(func->function);
			kw->EnterFunction(func);
			
			PyObject* code = PyObject_GetAttrString(func->function, "__code__");
			disasm = HybridPython_CreateDisassembler(code);
			stmt = HybridPython_DisassemblerProcess(disasm);
			RenameReservedNames(stmt, dialect, false, &renamed);
			
			if (stmt->kind != _stmt_kind::FunctionDef_kind)
			{
				PushError("Invalid argument : not a function definition in " __FUNCTION__);
				throw HybridPythonResult::INVALID_ARGUMENT;
			}
			func->args = kw->GetArgs(func->hurd, stmt->v.FunctionDef.args);
			DefineParameters(kw->_hybridizer, func->args);
			func->statements = kw->ProcessStatements(stmt->v.FunctionDef.body);
			kw->LeaveFunction();
		}

		result = kw->GetLambdaCUDA(func);

		delete kw; kw = nullptr;
		HybridPython_DestroyDisassembler(disasm);
	}
	catch (HybridPythonResult er)
	{
		RespellErrors(nullptr, renamed);
		if (kw != nullptr) delete kw;
		if (disasm != nullptr) HybridPython_DestroyDisassembler(disasm);

		throw er;
	}
	catch (PythonException* ex)
	{
		RespellErrors(ex, renamed);
		throw;
	}
	catch (...)
	{
		RespellErrors(nullptr, renamed);
		throw;
	}

	return result;
}

// Which front-end recovers the function body.
//
// false routes through Disassembler, which walks co_code with an opcode table
// frozen at CPython 3.6/3.7. That table is now wrong: of the 118 opcodes it
// knows, only 54 numbers still mean the same thing in 3.12, 55 of its
// mnemonics no longer exist (the BINARY_* family became BINARY_OP with an
// oparg in 3.11), and 77 current opcodes are unknown to it -- starting with
// RESUME, which 3.11 put at the head of every function. Worse, the numbering
// is reshuffled every release: 151 is RESUME in 3.12 and CALL_KW_BOUND_METHOD in
// 3.14, so a stale table misreads control flow silently rather than failing.
//
// true routes through inspect.getsource + ast.parse, which is version-stable
// and now the supported path (see HybAst.h).
//
// Directive: do not flip this back without first rebuilding the opcode table
// AND teaching Disassembler about inline CACHE entries, the exception table
// and co_linetable. Reading co_code is a per-release maintenance treadmill.
#define USE_INSPECT  true

PyObject* KernelWriter::BuildModule(PyObject* function, const TargetDialect* dialect)
{
	HybArena* arena = nullptr ;
	PyObject* result = nullptr;
	KernelWriter* kw = nullptr;
	stmt_ty stmt = nullptr;
	Disassembler* disasm = nullptr;
	// The user's names the target reserves, as they are renamed; see
	// ReservedNames.h. What a failure says is spelled back with them.
	std::set<std::string> renamed;

	try
	{
		if (!USE_INSPECT)
		{
			PyObject* code = PyObject_GetAttrString(function, "__code__");
			disasm = HybridPython_CreateDisassembler(code);
			stmt = HybridPython_DisassemblerProcess(disasm);
		}
		else 
		{
			// get source code
			std::string sourcecode = GetSourceCode(function);

			// create py arena and process source code
			arena = HybArena_New();

			stmt = GetFunctionStatementFromSource(arena, sourcecode);
		}
		RenameReservedNames(stmt, dialect, true, &renamed);
		kw = new KernelWriter(dialect);

		// A module's raises are numbered from one, across the kernel and
		// every device function it calls.
		sg_raises.clear();
		SetRaiseContext(function);

		kw->EnterFunction(&(kw->_globalFunction));
		kw->ProcessGlobalDefinition(stmt);
		kw->LeaveFunction();

		// process all the device functions -- NOTE: size of _functionsToProcess may change within the loop
		for (int k = 0; k < kw->_functionsToProcess.size(); ++k)
		{
			DeviceFunction* func = kw->_functionsToProcess[k];
			// Its own module, not the kernel's. KernelGlobalsScope pins the
			// kernel's globals for the whole of processfunction, and a device
			// function imported from elsewhere -- `from helpers import hypot2`
			// -- has its own, which nobody pinned: its body then resolved
			// against the kernel's module, so a helper that imports math while
			// the kernel does not was refused with a bare UNKNOWN_SYMBOL_TYPE.
			// The scope lives for this iteration and restores what was pinned,
			// so each function is transcoded against the module it was written
			// in.
			KernelGlobalsScope funcscope(func->function);
			SetRaiseContext(func->function);
			kw->EnterFunction(func);
			if (!USE_INSPECT)
			{
				PyObject* code = PyObject_GetAttrString(func->function, "__code__");
				disasm = HybridPython_CreateDisassembler(code);
				stmt = HybridPython_DisassemblerProcess(disasm);
			}
			else 
			{
				// get source code
				std::string sourcecode = GetSourceCode(func->function);
				// get statement
				stmt = GetFunctionStatementFromSource(arena, sourcecode);
			}
			RenameReservedNames(stmt, dialect, false, &renamed);
			if (stmt->kind != _stmt_kind::FunctionDef_kind)
			{
				PushError("Invalid argument : not a function definition in " __FUNCTION__);
				throw HybridPythonResult::INVALID_ARGUMENT;
			}
			func->args = kw->GetArgs(func->hurd, stmt->v.FunctionDef.args);
			DefineParameters(kw->_hybridizer, func->args);
			func->statements = kw->ProcessStatements(stmt->v.FunctionDef.body);
			kw->LeaveFunction();
		}

		result = kw->GetModule();

		delete kw; kw = nullptr;
		
		if (arena != nullptr)
			HybArena_Free(arena); 
		arena = nullptr;

		if (disasm != nullptr)
			HybridPython_DestroyDisassembler(disasm);
		disasm = nullptr;
	}
	catch (HybridPythonResult er)
	{
		RespellErrors(nullptr, renamed);
		if (kw != nullptr) delete kw;
		if (arena != nullptr) HybArena_Free(arena);
		if (disasm != nullptr) HybridPython_DestroyDisassembler(disasm);

		throw er;
	}
	catch (PythonException* ex)
	{
		RespellErrors(ex, renamed);
		throw;
	}
	catch (...)
	{
		RespellErrors(nullptr, renamed);
		throw;
	}

	return result;
}

struct stringbuffer
{
	size_t offset;
	size_t capacity;
	char* data;

	stringbuffer(size_t capa = 2048)
	{
		data = new char[capa];
		offset = 0;
		capacity = capa;
		data[0] = 0; // for empty buffers.
	}

	~stringbuffer()
	{
		delete[] data;
	}

	// Text, appended as it is. A lone string is not a format: generated CUDA
	// and a user's own string literal can both contain a per cent sign, and
	// snprintf would read it as a conversion. The "%s" is what makes that
	// impossible rather than merely unlikely.
	void write(const char* text)
	{
		offset += ::snprintf(data + offset, capacity - offset, "%s", text);
	}

	// A format and at least one thing to format. The first parameter is
	// mandatory on purpose: it means printf(x) does not compile, so a runtime
	// string can never arrive here as a format. gcc 11 cannot prove that of a
	// variadic template on its own and refuses the definition outright under
	// Ubuntu 22.04's -Werror=format-security, which is how this was found --
	// the build failed there while gcc 13 on 24.04 accepted it, because newer
	// gcc defers the diagnostic to instantiation and every call site passes a
	// literal.
	//
	// Directive: keep the first parameter mandatory. It is the whole guarantee.
	template <typename first, typename... rest>
	void printf(const char* format, first parameter, rest... parameters)
	{
		offset += ::snprintf(data + offset, capacity - offset, format,
			parameter, parameters...);
	}
};

/*

struct __device_f
{
	typedef float return_t;

	static float call();
};

float __device_f::call()
{
	return 42.0;
}

// Type your code here, or load an example.
__device_f::return_t square(int num) {
	return __device_f::call();
}


	*/

static void DeclareFunctionPrototype(const TargetDialect* dialect, FunctorDef* func, stringbuffer& buffer)
{
	if (func->returntype == nullptr)
		throw HybridPythonResult::UNKNOWN_RETURN_TYPE;
	buffer.printf("struct %s \n{\n\ttypedef %s return_t ; \n", func->holdertypename.c_str(), func->returntype->_name.c_str());
	PyObject* capture = func->getcapture();
	buffer.printf("\tstatic %s  %s  call (", dialect->deviceQualifier, func->returntype->_name.c_str());
	// The thread context first, where the target has one.
	const bool context = (dialect->contextParameter != nullptr);
	if (context)
		buffer.write(dialect->contextParameter);
	if (capture != nullptr)
		buffer.printf("%sconst hybpython::thing& __closure__ ", context ? " , " : "");
	for (int k = 0; k < func->args.size(); ++k)
	{
		if (context || (capture != nullptr) || (k != 0)) buffer.write(" , ");
		buffer.printf("%s %s", func->args.args[k].type->_name.c_str(), func->args.args[k].name.c_str());
		// The default goes on the declaration only. C++ forbids repeating it on
		// the out-of-class definition below, which is why the two loops that
		// look identical to this one do not carry it.
		if (!func->args.args[k].defaultvalue.empty())
			buffer.printf(" = %s", func->args.args[k].defaultvalue.c_str());
	}
	buffer.write(") ;\n");

	buffer.write("} ;\n");
}

// Puts a freshly created object in the dict and lets go of it. A nullptr
// value means the object could not be built -- most often text that is not
// valid UTF-8 -- and must not reach PyDict_SetItemString, which dereferences
// it. None of the call sites used to drop the reference either.
static void SetOwned(PyObject* dict, const char* key, PyObject* value)
{
	if (value == nullptr)
	{
		PyErr_Clear();
		PushError(std::string("Could not build the value for '") + key +
			"'; the text is probably not valid UTF-8");
		throw HybridPythonResult::NULL_POINTER_EXCEPTION;
	}
	int rc = PyDict_SetItemString(dict, key, value);
	Py_DECREF(value);
	if (rc != 0)
	{
		PyErr_Clear();
		PushError(std::string("Could not store '") + key + "' in the result");
		throw HybridPythonResult::NULL_POINTER_EXCEPTION;
	}
}

// The order the device functions' structs have to be declared in.
//
// A function that returns another one's call result directly --
// `def outer(x): return inner(x)` -- gets the return type
// `<inner's holder>::return_t`, and its own struct declares
// `typedef <that> return_t`, which needs inner's struct to be *complete*. A
// forward declaration cannot satisfy that, so the declarations have to be
// ordered.
//
// They were emitted in whatever order the map held, which was alphabetical by
// the generated name. So `def a_caller(x): return z_callee(x)` declared
// a_caller first and NVRTC answered "name followed by :: must be a class or
// namespace name" at the typedef, pointing into generated code. Two ordinary
// helpers in one file, in the wrong alphabetical order, and nothing in the
// matrix had happened to be named that way around.
//
// Callee first, then: repeatedly take any function whose return type does not
// name a holder that is still waiting. If a cycle ever appears -- it cannot be
// written today, since that needs mutual recursion, which this transcoder does
// not support -- the stragglers go out in map order, which is what used to
// happen to all of them.
std::vector<DeviceFunction*> KernelWriter::InDeclarationOrder()
{
	// In the order they were found, which is the order of the source -- not
	// the map's, which is the order of their PyObject* addresses and so of
	// wherever the allocator put each function: the same kernel came out with
	// its device functions the other way round on another machine.
	// _functionsToProcess holds the same functions, appended as each one is
	// registered.
	std::vector<DeviceFunction*> waiting(_functionsToProcess.begin(), _functionsToProcess.end());

	std::vector<DeviceFunction*> ordered;
	bool progress = true;
	while (!waiting.empty() && progress)
	{
		progress = false;
		for (size_t k = 0; k < waiting.size(); )
		{
			const std::string ret = (waiting[k]->returntype == nullptr)
				? std::string() : waiting[k]->returntype->_name;

			bool blocked = false;
			for (size_t j = 0; (j < waiting.size()) && !blocked; ++j)
				if ((j != k) &&
					(ret.find(waiting[j]->holdertypename + "::") != std::string::npos))
					blocked = true;

			if (blocked)
			{
				++k;
				continue;
			}
			ordered.push_back(waiting[k]);
			waiting.erase(waiting.begin() + k);
			progress = true;
		}
	}
	for (size_t k = 0; k < waiting.size(); ++k)
		ordered.push_back(waiting[k]);
	return ordered;
}

PyObject* KernelWriter::GetLambdaCUDA(LambdaFunction* lambda)
{
	PyObject* result = PyDict_New();
	PyDict_SetItemString(result, "version", PyLong_FromLong(42));

	stringbuffer buffer(1024 * 64); // 64 kB for lambda...

	// get all other functions used by lambda
	buffer.write("// declare all functions -- prototypes \n");

	const std::vector<DeviceFunction*> declaration_order = InDeclarationOrder();
	for (size_t f = 0; f < declaration_order.size(); ++f)
	{
		DeclareFunctionPrototype(_dialect, declaration_order[f], buffer);
	}
	buffer.write("\n");

	buffer.write("// declare all functions -- implementations \n");
	// Same order, though the bodies do not need one: every struct is complete
	// by now. Reading the generated CUDA is easier when the two halves match.
	for (size_t f = 0; f < declaration_order.size(); ++f)
	{
		DeviceFunction* func = declaration_order[f];
		buffer.printf("%s  %s  %s (", _dialect->deviceQualifier, func->returntype->_name.c_str(), func->getname().c_str());
		WriteContextParameter(func->args.size() != 0, buffer);
		for (int k = 0; k < func->args.size(); ++k)
		{
			if (k != 0) buffer.write(" , ");
			buffer.printf("%s %s", func->args.args[k].type->_name.c_str(), func->args.args[k].name.c_str());
		}
		buffer.write(") \n");
		buffer.write("{\n");
		for (int k = 0; k < func->statements.size(); ++k)
		{
			buffer.printf("\t%s\n", func->statements[k].c_str());
		}
		buffer.write("}\n");
		buffer.write("\n");
	}
	buffer.write("\n");

	// a guard, just in case...
	char guard[256];
	::snprintf(guard, 256, "__HYBPYTHON_LAMBDA_GUARD_%p__", lambda);

	buffer.printf("#ifndef %s\n", guard);
	buffer.printf("#define %s\n", guard);

	// declare lambda prototype -- TODO add capture as well (if applicable)...
	DeclareFunctionPrototype(_dialect, lambda, buffer);

	// declare lambda body
	buffer.printf("%s  %s  %s (", _dialect->deviceQualifier, lambda->returntype->_name.c_str(), lambda->getname().c_str());

	PyObject* capture = lambda->getcapture();
	if (capture != nullptr)
		buffer.write("const hybpython::thing& __closure__ , ");

	for (int k = 0; k < lambda->args.size(); ++k)
	{
		if (k != 0) buffer.write(" , ");
		buffer.printf("%s %s", lambda->args.args[k].type->_name.c_str(), lambda->args.args[k].name.c_str());
	}
	buffer.write(") \n");
	buffer.write("{\n");
	for (int k = 0; k < lambda->statements.size(); ++k)
	{
		buffer.printf("\t%s\n", lambda->statements[k].c_str());
	}
	buffer.write("}\n");
	buffer.write("\n");

	stringbuffer funcinputtypes(1024 * 4); // , is prepend
	stringbuffer funcinputthings(1024 * 4); // , is prepend

	if (capture != nullptr)
	{
		funcinputtypes.write(" , hybpython::thing const &");
		funcinputthings.write(" , hybpython::thing const &");
	}
	for (int k = 0; k < lambda->args.size(); ++k)
	{
		funcinputtypes.write(" , "); funcinputthings.write(" , ");
		funcinputtypes.printf("%s", lambda->args.args[k].type->_name.c_str());
		funcinputthings.write("hybpython::thing");
	}

	char pointername[64];
	::snprintf(pointername, 64, "g_lambdaptr__%s", lambda->holdertypename.c_str());

	buffer.printf("%s void* %s = (void*) hybpython::thingified_func<%s,%s%s>::%s<%s%s> ;\n",
		_dialect->deviceQualifier,
		pointername,
		lambda->returntype == HybType::builtin<void>() ? "false" : "true",
		lambda->returntype->_name.c_str(),
		funcinputtypes.data,
		// which function
		capture == nullptr ? "call" : "capturecall",
		lambda->getname().c_str(),
		funcinputthings.data);
	buffer.write("\n");

	buffer.printf("#endif // %s\n", guard);

	SetOwned(result, "source", PyUnicode_FromString(buffer.data));
	SetOwned(result, "cuda", PyUnicode_FromString(buffer.data));
	SetOwned(result, "target", PyUnicode_FromString(_dialect->name));
	SetOwned(result, "lambdapointername", PyUnicode_FromString(pointername));

	// add global function argument types
	PyObject* argtypelist = PyList_New(lambda->args.size());
	if (argtypelist == nullptr)
	{
		PyErr_Clear();
		PushError("Could not allocate the argument type list");
		throw HybridPythonResult::NULL_POINTER_EXCEPTION;
	}
	for (int k = 0; k < lambda->args.size(); ++k)
	{
		PyObject* name = PyUnicode_FromString(lambda->args.args[k].type->_name.c_str());
		if (name == nullptr)
		{
			PyErr_Clear();
			Py_DECREF(argtypelist);
			PushError("An argument type name is not valid UTF-8");
			throw HybridPythonResult::NULL_POINTER_EXCEPTION;
		}
		PyList_SetItem(argtypelist, k, name); // steals the reference
	}

	SetOwned(result, "argtypes", argtypelist);

	// TODO: capture here !
	
	// attach dict to object
	PyObject_SetAttrString(lambda->lambda, HYBRID_CUDA_ATTR_NAME, result);

	return result;
}

PyObject* KernelWriter::GetModule()
{
	PyObject* result = PyDict_New();
	PyDict_SetItemString(result, "version", PyLong_FromLong(42));
	// Generate CUDA -- 64 MB should suffice for code...
	stringbuffer buffer (1024 * 1024 * 64);

	buffer.write("// GENERATED BY HYBRIDIZER/PYTHON \n");
	buffer.write("\n");
	buffer.write(_dialect->includeLine);
	buffer.write("\n");

	buffer.write("// declare all functions -- prototypes \n");

	const std::vector<DeviceFunction*> declaration_order = InDeclarationOrder();
	for (size_t f = 0; f < declaration_order.size(); ++f)
	{
		DeclareFunctionPrototype(_dialect, declaration_order[f], buffer);
	}
	buffer.write("\n");

	buffer.write("// declare all functions -- implementations \n");
	// Same order, though the bodies do not need one: every struct is complete
	// by now. Reading the generated CUDA is easier when the two halves match.
	for (size_t f = 0; f < declaration_order.size(); ++f)
	{
		DeviceFunction* func = declaration_order[f];
		buffer.printf("%s  %s  %s (", _dialect->deviceQualifier, func->returntype->_name.c_str(), func->getname().c_str());
		WriteContextParameter(func->args.size() != 0, buffer);
		for (int k = 0; k < func->args.size(); ++k)
		{
			if (k != 0) buffer.write(" , ");
			buffer.printf("%s %s", func->args.args[k].type->_name.c_str(), func->args.args[k].name.c_str());
		}
		buffer.write(") \n");
		buffer.write("{\n");
		for (int k = 0; k < func->statements.size(); ++k)
		{
			buffer.printf("\t%s\n", func->statements[k].c_str());
		}
		buffer.write("}\n");
		buffer.write("\n");
	}
	buffer.write("\n");

	buffer.write("// declare global function \n");
	buffer.write(_dialect->entryLinkage);
	// The Python name, unless the target reserves it (`kernel` on Metal).
	buffer.printf("%s %s (", _dialect->entryQualifier, TargetSpelling(_dialect, _globalFunction.getname()).c_str());
	if (_dialect->blockParameters != nullptr)
	{
		WriteBlockEntry(buffer);
		return FinishModule(result, buffer);
	}
	for (int k = 0; k < _globalFunction.args.size(); ++k)
	{
		if (k != 0) buffer.write(" , ");
		buffer.printf("%s %s", _globalFunction.args.args[k].type->_name.c_str(), _globalFunction.args.args[k].name.c_str());
		// Declaration and definition in one, so the default belongs here. The
		// launcher passes every argument regardless -- "argtypes" below lists
		// them all -- so a default on a kernel entry point documents the Python
		// signature and nothing more.
		if (!_globalFunction.args.args[k].defaultvalue.empty())
			buffer.printf(" = %s", _globalFunction.args.args[k].defaultvalue.c_str());
	}
	buffer.write(") \n");
	buffer.write("{\n");
	// A device function's holder struct declares return_t, and a raise leaves
	// with `return return_t();`. Declared here as well, so that the same
	// statement is a plain return in the kernel.
	buffer.write("\ttypedef void return_t ;\n");
	for (int k = 0; k < _globalFunction.statements.size(); ++k)
	{
		buffer.printf("\t%s\n", _globalFunction.statements[k].c_str());
	}
	buffer.write("}\n");
	buffer.write("\n");

	return FinishModule(result, buffer);
}

// The entry point of a target whose arguments arrive as one block (Metal):
// its own parameters, a prologue that builds the thread context, then each
// argument read from its slot -- sizeof(thing) bytes apiece, as the launcher
// marshals them -- into a local of its declared type, so that the body reads
// the same as CUDA's. The comment line is what the backend reads the
// argument count and the arena sizes from.
void KernelWriter::WriteBlockEntry(stringbuffer& buffer)
{
	const unsigned threadArena = _hybridizer->_threadArena;
	const unsigned groupArena = _hybridizer->_groupArena;
	buffer.write(_dialect->blockParameters);
	buffer.write(") \n");
	buffer.write("{\n");
	buffer.printf("\t// hybridizer launch: arguments %d thread-arena %u group-arena %u\n",
		_globalFunction.args.size(), threadArena, groupArena);
	buffer.write("\t");
	buffer.printf(_dialect->blockPrologue, threadArena, groupArena);
	buffer.write("\n");
	for (int k = 0; k < _globalFunction.args.size(); ++k)
	{
		const char* type = _globalFunction.args.args[k].type->_name.c_str();
		buffer.printf("\t%s %s = *(hyb_global const %s*)(__hybargs + sizeof(hybpython::thing) * %d) ;\n",
			type, _globalFunction.args.args[k].name.c_str(), type, k);
	}
	buffer.write("\ttypedef void return_t ;\n");
	for (int k = 0; k < _globalFunction.statements.size(); ++k)
	{
		buffer.printf("\t%s\n", _globalFunction.statements[k].c_str());
	}
	buffer.write("}\n");
	buffer.write("\n");
}

// The thread context as a function's first parameter, where the target has
// one, and the separator when parameters follow.
void KernelWriter::WriteContextParameter(bool more, stringbuffer& buffer)
{
	if (_dialect->contextParameter == nullptr)
		return;
	buffer.write(_dialect->contextParameter);
	if (more)
		buffer.write(" , ");
}

PyObject* KernelWriter::FinishModule(PyObject* result, stringbuffer& buffer)
{
	// SetOwned, not PyDict_SetItemString: a PyUnicode_FromString that fails
	// returns nullptr, and text that is not valid UTF-8 used to take the
	// interpreter down here rather than raise.
	// "source", and "cuda" as well for the CUDA target: the name every caller
	// read the generated source by before there was another. "target" says
	// which it is.
	SetOwned(result, "source", PyUnicode_FromString(buffer.data));
	if (::strcmp(_dialect->name, "cuda") == 0)
		SetOwned(result, "cuda", PyUnicode_FromString(buffer.data));
	SetOwned(result, "target", PyUnicode_FromString(_dialect->name));
	// The Python function's name, which every message shows. The entry
	// point is called so too, except when the target reserves the name: its
	// own is then under "entrypoint", which launch looks the kernel up by. A
	// dict without the key -- every kernel whose name is not reserved, and
	// any made before the key existed -- is looked up by kernelname.
	SetOwned(result, "kernelname", PyUnicode_FromString(_globalFunction.getname().c_str()));
	const std::string entrypoint = TargetSpelling(_dialect, _globalFunction.getname());
	if (entrypoint != _globalFunction.getname())
		SetOwned(result, "entrypoint", PyUnicode_FromString(entrypoint.c_str()));

	// add global function argument types
	PyObject* argtypelist = PyList_New(_globalFunction.args.size());
	if (argtypelist == nullptr)
	{
		PyErr_Clear();
		PushError("Could not allocate the argument type list");
		throw HybridPythonResult::NULL_POINTER_EXCEPTION;
	}
	for (int k = 0; k < _globalFunction.args.size(); ++k)
	{
		// The declared type, which for a typed array is what the launcher
		// checks the argument's dtype against.
		PyObject* name = PyUnicode_FromString(_globalFunction.args.args[k].declared->_name.c_str());
		if (name == nullptr)
		{
			PyErr_Clear();
			Py_DECREF(argtypelist);
			PushError("An argument type name is not valid UTF-8");
			throw HybridPythonResult::NULL_POINTER_EXCEPTION;
		}
		PyList_SetItem(argtypelist, k, name); // steals the reference
	}

	SetOwned(result, "argtypes", argtypelist);

	if (_dialect->real == RealFormat::Binary32)
	{
		SetOwned(result, "precision", PyUnicode_FromString("single"));
		PyObject* names = PyList_New(_globalFunction.args.size());
		if (names == nullptr)
		{
			PyErr_Clear();
			PushError("Could not allocate the argument name list");
			throw HybridPythonResult::NULL_POINTER_EXCEPTION;
		}
		for (int k = 0; k < _globalFunction.args.size(); ++k)
		{
			// As the user wrote it: the launcher's messages name it.
			const std::string& spelled = _globalFunction.args.args[k].name;
			const std::string python = (spelled.compare(0, ::strlen(kReservedPrefix), kReservedPrefix) == 0)
				? spelled.substr(::strlen(kReservedPrefix)) : spelled;
			PyObject* name = PyUnicode_FromString(python.c_str());
			if (name == nullptr)
			{
				PyErr_Clear();
				Py_DECREF(names);
				PushError("An argument name is not valid UTF-8");
				throw HybridPythonResult::NULL_POINTER_EXCEPTION;
			}
			PyList_SetItem(names, k, name);  // steals the reference
		}
		SetOwned(result, "argnames", names);
	}

	// Which way each parameter goes, from In[...] or Out[...] around its
	// annotation: "in", "out", or "inout" for neither. What launch reads to
	// skip the copy of an array that does not need it.
	PyObject* directions = PyList_New(_globalFunction.args.size());
	if (directions == nullptr)
	{
		PyErr_Clear();
		PushError("Could not allocate the argument direction list");
		throw HybridPythonResult::NULL_POINTER_EXCEPTION;
	}
	for (int k = 0; k < _globalFunction.args.size(); ++k)
	{
		const ParameterDirection direction = _globalFunction.args.args[k].direction;
		PyList_SetItem(directions, k, PyUnicode_FromString(   // steals the reference
			(direction == ParameterDirection::In) ? "in" :
			(direction == ParameterDirection::Out) ? "out" : "inout"));
	}
	SetOwned(result, "argdirections", directions);

	// What each code the device can report means: (type, message, function,
	// file, line), the code being the position plus one. Empty for a kernel
	// with no raise and no assert, which is how the launcher knows there is
	// nothing to read back.
	PyObject* raises = PyList_New(0);
	if (raises == nullptr)
	{
		PyErr_Clear();
		PushError("Could not allocate the list of raises");
		throw HybridPythonResult::NULL_POINTER_EXCEPTION;
	}
	for (size_t k = 0; k < sg_raises.size(); ++k)
	{
		const RaiseRecord& r = sg_raises[k];
		PyObject* record = Py_BuildValue("(ssssi)", r.type.c_str(), r.message.c_str(),
			r.function.c_str(), r.file.c_str(), r.line);
		if ((record == nullptr) || (PyList_Append(raises, record) != 0))
		{
			PyErr_Clear();
			Py_XDECREF(record);
			Py_DECREF(raises);
			PushError("A raise's type, message or file name is not valid UTF-8");
			throw HybridPythonResult::NULL_POINTER_EXCEPTION;
		}
		Py_DECREF(record);
	}
	SetOwned(result, "raises", raises);

	return result;
}

#pragma region Transcoder Callbacks

#include "core/Errors.h"

static void sg_NestedFunctionDeclPrinterCallback(void* handle, const char* line)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	ThrowNotImplemented();
}

static void sg_NestedFunctionBodyPrinterCallback(void* handle, const char* line)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	ThrowNotImplemented();
}

static void sg_KernelPrinterCallback(void* handle, const char* line)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	ckw->AppendStatement(line);
}

static const char* sg_TypeNameCallback(void* handle, const char* symbol)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	HybType* symbolType = ckw->GetSymbolType(symbol);
	if (symbolType == nullptr)
		return nullptr;
	return symbolType->_name.c_str();
}

// A module-level name's value, for the transcoder to fold into the kernel.
//
// GetSymbolType has always answered for these -- it looks the name up in the
// module and reports the type of whatever is bound to it -- but nothing ever
// emitted a definition, so a kernel reading a module-level constant reached
// NVRTC as a bare identifier and failed there, naming the user's own variable.
//
// A function is not one of these: its name goes through GetSymbolMap, which
// turns it into a __devicefunction_ name and queues the function for
// transcoding. Nor is `range`, which GetSymbolType answers for separately.
static PyObject* sg_GlobalValueCallback(void* handle, const char* symbol)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	return ckw->GetGlobalValue(symbol);
}

static const char* sg_SymbolMapCallback(void* handle, const char* symbol)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	return ckw->GetSymbolMap(symbol);
}

static const char* sg_FunctionReturnTypeCallback(void* handle, const char* symbol, int argcount, const char** argtypes)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	return ckw->GetFunctionReturnType(symbol, argcount, argtypes);
}

static const char* sg_ParameterNameCallback(void* handle, const char* symbol, int index)
{
	return ((KernelWriter*)handle)->GetParameterName(symbol, index);
}

static const char* sg_AttributeTypeCallback(void* handle, const char* valuetype, const char* attribute)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	return HybType::getthing()->_name.c_str();
	//ThrowNotImplemented();
}

// Was never implemented, and never passed either -- see the CreateHybridizer
// declaration above. Express<Subscript_kind> calls it for every a[i], so any
// kernel touching an array needed it.
//
// Mirrors sg_AttributeTypeCallback: hand back the dynamic "thing" type and let
// hybpython::index_helper<parent, index, result>::get resolve the real element
// type in C++ template-land, which is where this design puts dynamic typing.
static const char* sg_IndexerTypeCallback(void* handle, const char* parentType, const char* indexerType)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	(void)ckw;
	(void)parentType;
	(void)indexerType;
	return HybType::getthing()->_name.c_str();
}

static const char* sg_AttributeSetterTypeCallback(void* handle, const char* valuetype, const char* attribute, const char* rht_type)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	ThrowNotImplemented();
}

static const char* sg_InferTypeCallback(void* handle, InferenceKind infer, const char* left, const char* right)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	return ckw->InferType(infer, left, right);
}

static void sg_DefineFunctionReturnCallback(void* handle, const char* symbol, int argcount, const char** argtypes, const char* returntype)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	ThrowNotImplemented();
}

static void sg_ReturnStatementCallback(void* handle, const char* returntype)
{
	KernelWriter* ckw = (KernelWriter*)handle;
	ckw->DefineFunctionReturn(returntype);
}

#pragma endregion

#pragma region Constructor and Destructor

// extern "C" __declspec(dllexport) Transcoder* _cdecl HybridPython_CreateHybridizer(
// 	void* handle, LinePrinterCallback cb, TypeNameCallback tn, SymbolMapCallback sm, FunctionReturnTypeCallback frt, AttributeTypeCallback at,
// 	InferTypeCallback it, AttributeSetterTypeCallback ast);

KernelWriter::KernelWriter(const TargetDialect* dialect)
	: _dialect(dialect)
{
	// Every caller passes the backend's dialect; there is no default target
	// down here, the entry points choose it.
	if (_dialect == nullptr)
		throw HybridPythonResult::INVALID_ARGUMENT;
	// Passed typed, not as void*: the parameter list is the one thing here that
	// has already gone wrong silently, and this is what makes the compiler check
	// that each callback lands in the slot it belongs to.
	_hybridizer = HybridPython_CreateHybridizer(this,
		sg_NestedFunctionDeclPrinterCallback,
		sg_NestedFunctionBodyPrinterCallback,
		sg_KernelPrinterCallback,
		sg_TypeNameCallback,
		sg_GlobalValueCallback,
		sg_SymbolMapCallback,
		sg_FunctionReturnTypeCallback,
		sg_ParameterNameCallback,
		sg_IndexerTypeCallback,
		sg_AttributeTypeCallback,
		sg_InferTypeCallback,
		sg_AttributeSetterTypeCallback,
		sg_DefineFunctionReturnCallback,
		sg_ReturnStatementCallback);
	_hybridizer->_dialect = _dialect;
}

KernelWriter::~KernelWriter()
{
	HybridPython_DestroyHybridizer(_hybridizer);
	_hybridizer = nullptr;
	for (auto iter = _symbols.begin(); iter != _symbols.end(); ++iter)
	{
		delete (*iter).second;
	}
}

#pragma endregion

// The last identifier of a dotted name: `float32` for numpy.float32, np.float32
// and a bare float32 alike. Empty for anything that is not a name.
static std::string LastIdentifier(expr_ty expr)
{
	if (expr == nullptr)
		return std::string();
	if (expr->kind == _expr_kind::Name_kind)
		return KernelWriter::TO_STRING(expr->v.Name.id);
	if (expr->kind == _expr_kind::Attribute_kind)
		return KernelWriter::TO_STRING(expr->v.Attribute.attr);
	return std::string();
}

// `NDArray[numpy.float32]` as a parameter's annotation: the typed array it
// declares, or nullptr when the annotation is not an NDArray subscript at all.
//
// numpy.typing's own spelling, so that the annotation a type checker reads is
// the one the transcoder reads. It is matched by name, the way `int` and
// `float` are: the source is all there is to go on, and the annotation of a
// function compiled under `from __future__ import annotations` is not even
// evaluated. So the element type has to be written as numpy's own name for it,
// under whatever the module calls numpy.
static HybType* TypedArrayAnnotation(expr_ty annotation, const std::string& parameter,
	const TargetDialect* dialect)
{
	if ((annotation == nullptr) || (annotation->kind != _expr_kind::Subscript_kind))
		return nullptr;
	if (LastIdentifier(annotation->v.Subscript.value) != "NDArray")
		return nullptr;

	slice_ty slice = annotation->v.Subscript.slice;
	std::string element;
	if ((slice != nullptr) && (slice->kind == _slice_kind::Index_kind))
		element = LastIdentifier(slice->v.Index.value);

	static const struct { const char* numpyname; const char* celltype; } elements[] = {
		{ "float64", "double" },
		{ "float32", "float" },
		{ "int64",   "int64_t" },
		{ "int32",   "int32_t" },
		{ "int16",   "int16_t" },
		{ "int8",    "int8_t" },
		{ "uint64",  "uint64_t" },
		{ "uint32",  "uint32_t" },
		{ "uint16",  "uint16_t" },
		{ "uint8",   "uint8_t" },
		{ "bool_",   "bool" },
		{ "bool",    "bool" },
		// Python's float is numpy's float64. Python's int is left out on
		// purpose: which numpy integer it means depends on the platform and
		// the numpy version, and a kernel that reads the wrong width reads
		// the wrong numbers.
		{ "float",   "double" },
	};
	for (size_t k = 0; k < sizeof(elements) / sizeof(elements[0]); ++k)
		if (element == elements[k].numpyname)
		{
			if ((dialect->real == RealFormat::Binary32) && ((element == "float64") || (element == "float")))
				ThrowNotImplemented("the annotation of '" + parameter + "': NDArray[" +
					element + "] requires float64, which Metal precision='single' does not support; use NDArray[numpy.float32]");
			return HybType::typedarray(elements[k].celltype);
		}

	ThrowNotImplemented("the annotation of '" + parameter + "': NDArray[" +
		(element.empty() ? std::string("...") : element) + "] is not an array a kernel can "
		"hold; the element type is one of numpy's float64, float32, int64, int32, int16, "
		"int8, uint64, uint32, uint16, uint8 or bool_");
}

// `In[...]` or `Out[...]` around a parameter's annotation, or a bare `In` or
// `Out`: which way the parameter goes, and the annotation inside -- nullptr
// for a bare one, which declares an untyped array or a list. Any other
// annotation comes back as it is, going both ways.
//
// Matched by name, as NDArray is, and for the same reason: the source is what
// is read. Neither name was a valid annotation before -- a Name had to be a
// builtin and a Subscript had to be NDArray -- so no kernel that transcoded
// reads differently now.
static expr_ty DirectionAnnotation(expr_ty annotation, ParameterDirection* direction)
{
	*direction = ParameterDirection::InOut;
	if (annotation == nullptr)
		return nullptr;
	const bool subscript = (annotation->kind == _expr_kind::Subscript_kind);
	const std::string marker = LastIdentifier(subscript ? annotation->v.Subscript.value : annotation);
	if ((marker != "In") && (marker != "Out"))
		return annotation;
	*direction = (marker == "In") ? ParameterDirection::In : ParameterDirection::Out;
	if (!subscript)
		return nullptr;
	slice_ty slice = annotation->v.Subscript.slice;
	if ((slice != nullptr) && (slice->kind == _slice_kind::Index_kind) && (slice->v.Index.value != nullptr))
		return slice->v.Index.value;
	return annotation;   // In[a:b] or In[a, b]: refused by GetArgs, as anything not NDArray
}

// The refusal of `In[...]` or `Out[...]` around anything but NDArray[...].
[[noreturn]] static void ThrowDirectionAnnotation(const std::string& parameter,
	ParameterDirection direction, expr_ty inner)
{
	const std::string marker = (direction == ParameterDirection::In) ? "In" : "Out";
	const std::string name = LastIdentifier(inner);
	const std::string shown = "the annotation of '" + parameter + "': " + marker + "[" +
		(name.empty() ? std::string("...") : name) + "]";
	if ((name == "int") || (name == "float") || (name == "bool") || (name == "complex"))
		throw new PythonException(HybridPythonResult::INVALID_ARGUMENT, shown +
			"; a number is passed by value, and In and Out say which way an array or a list goes");
	throw new PythonException(HybridPythonResult::INVALID_ARGUMENT, shown +
		"; In and Out wrap an NDArray[...] annotation, or stand alone for an untyped "
		"array or a list");
}

FunctionArgs KernelWriter::GetArgs(TypeHurd& hurd, arguments_ty args)
{
	if (args->vararg != nullptr)
	{
		PushError("Not Implemented Exception : variable arguments not supported for device-code in " __FUNCTION__);
		throw 1;
	}
	if (args->kwarg != nullptr)
	{
		PushError("Not Implemented Exception : KW arguments not supported for device-code in " __FUNCTION__);
		throw 1;
	}

	// Same shape, and previously unchecked: silently dropping keyword-only
	// parameters would emit a kernel whose signature does not match the call.
	if (args->kwonlyargs != nullptr && args->kwonlyargs->size != 0)
	{
		PushError("Not Implemented Exception : keyword-only arguments not supported for device-code in " __FUNCTION__);
		throw 1;
	}

	// Python attaches defaults to the LAST parameters: def f(a, b=1, c=2) has
	// three parameters and two defaults. (defaults is a sequence, not an
	// optional node -- an argument list with none still carries an allocated
	// zero-length asdl_seq, which is why the check that used to be here
	// rejected every function and had therefore never run.)
	const int nbargs = (args->args == nullptr) ? 0 : (int)(args->args->size);
	const int nbdefaults = (args->defaults == nullptr) ? 0 : (int)(args->defaults->size);
	if (nbdefaults > nbargs)
	{
		PushError("Invalid argument : more defaults than parameters in " __FUNCTION__);
		throw HybridPythonResult::INVALID_ARGUMENT;
	}
	const int firstdefault = nbargs - nbdefaults;

	FunctionArgs res;
	if (args->args != nullptr)
	{
		for (int k = 0; k < args->args->size; ++k)
		{
			arg_ty arg = (arg_ty)(args->args->elements[k]);

			std::string name = TO_STRING(arg->arg);

			ParameterDirection direction;
			expr_ty annotation = DirectionAnnotation(arg->annotation, &direction);

			HybType* argtype = nullptr;
			HybType* declared = nullptr;
			if (annotation != nullptr)
				declared = TypedArrayAnnotation(annotation, name, _dialect);
			if (declared != nullptr)
			{
				// The parameter itself stays a thing; see FunctionArg.
				argtype = HybType::getthing();
			}
			else if (annotation != nullptr)
			{
				if (direction != ParameterDirection::InOut)
					ThrowDirectionAnnotation(name, direction, annotation);
				if (annotation->kind != _expr_kind::Name_kind)
				{
					PushError("Application Exception : argument annotation is not a name in " __FUNCTION__);
					throw 1;
				}
				std::string argtypename = TO_STRING(annotation->v.Name.id);
				argtype = hurd.GetType(argtypename);
				if (argtype == nullptr)
				{
					PushError("Application Exception : argument annotation is not a known builtin in " __FUNCTION__);
					throw 1;
				}
			}
			else {
				//argtype = hurd.BuildTypeName("__arg_" + name + "_t");
				argtype = HybType::getthing();
			}

			// The default value is expressed by the Transcoder, not formatted
			// here. A second place in this code base that turns Python literals
			// into CUDA is precisely how the two sides kept drifting apart; and
			// a default is an arbitrary expression, so there is nothing to be
			// gained by special-casing the literals.
			std::string defaultvalue;
			if (k >= firstdefault)
			{
				HybType* defaulttype = nullptr;
				defaultvalue = HybridPython_ExpressExpression(_hybridizer,
					(expr_ty)(args->defaults->elements[k - firstdefault]), &defaulttype);
				// Converted to the parameter's own type exactly the way a call
				// site converts an argument, through hybpython::cast.
				if ((defaulttype != nullptr) && (defaulttype->_name != argtype->_name))
					defaultvalue = "hybpython::cast<" + argtype->_name + "," +
						defaulttype->_name + ">::from (" + defaultvalue + ")";
			}

			res.args.push_back(FunctionArg(name, argtype, defaultvalue, declared));
			res.args.back().direction = direction;
		}
	}

	return res;
}

void KernelWriter::ProcessGlobalDefinition(stmt_ty functiondef)
{
	if (functiondef->kind != _stmt_kind::FunctionDef_kind)
	{
		PushError("Invalid argument : not a function definition in " __FUNCTION__);
		throw 1;
	}

	if (0 != _globalFunction.args.size())
	{
		PushError("Invalid State : _globalFunction not new in " __FUNCTION__);
		throw 1;
	}
	if (0 != _globalFunction.statements.size())
	{
		PushError("Invalid State : _globalFunction not new in " __FUNCTION__);
		throw 1;
	}

	_globalFunction.setname(TO_STRING(functiondef->v.FunctionDef.name));
	_globalFunction.args = GetArgs(_globalFunction.hurd, functiondef->v.FunctionDef.args);

	// IF KNOWN SHOULD BE VOID !! ... functiondef->v.FunctionDef.returns;
	HybridPython_EnterFunctionScope(_hybridizer);
	
	// define args
	DefineParameters(_hybridizer, _globalFunction.args);

	_globalFunction.statements = ProcessStatements(functiondef->v.FunctionDef.body);

	HybridPython_LeaveFunctionScope(_hybridizer);
}

// TODO : avoid multiple copies of strings with std::move
std::vector<std::string> KernelWriter::ProcessStatements(asdl_seq * stmts)
{
	std::vector<std::string> result; // may be empty !!
	if (stmts != nullptr)
	{
		for (int k = 0; k < stmts->size; ++k)
		{
			std::vector<std::string> statement = ProcessStatement((stmt_ty)(stmts->elements[k]));
			result.reserve(result.size() + statement.size());
			for (int j = 0; j < statement.size(); ++j)
			{
				result.push_back(statement[j]);
			}
		}
	}
	return result;
}

extern "C" __declspec(dllexport) HybridPythonResult _cdecl HybridPython_ExpressStatement(
	Transcoder* hyb, stmt_ty statement);

// Names for diagnostics only -- a bare NOT_IMPLEMENTED says nothing about
// which line of the user's kernel the transcoder choked on.
static const char* StatementKindName(stmt_ty stmt)
{
	if (stmt == nullptr)
		return "<null>";
	switch (stmt->kind)
	{
	case FunctionDef_kind:      return "FunctionDef";
	case AsyncFunctionDef_kind: return "AsyncFunctionDef";
	case ClassDef_kind:         return "ClassDef";
	case Return_kind:           return "Return";
	case Delete_kind:           return "Delete";
	case Assign_kind:           return "Assign";
	case AugAssign_kind:        return "AugAssign";
	case AnnAssign_kind:        return "AnnAssign";
	case For_kind:              return "For";
	case AsyncFor_kind:         return "AsyncFor";
	case While_kind:            return "While";
	case If_kind:               return "If";
	case With_kind:             return "With";
	case AsyncWith_kind:        return "AsyncWith";
	case Raise_kind:            return "Raise";
	case Try_kind:              return "Try";
	case Assert_kind:           return "Assert";
	case Import_kind:           return "Import";
	case ImportFrom_kind:       return "ImportFrom";
	case Global_kind:           return "Global";
	case Nonlocal_kind:         return "Nonlocal";
	case Expr_kind:             return "Expr";
	case Pass_kind:             return "Pass";
	case Break_kind:            return "Break";
	case Continue_kind:         return "Continue";
	default:                    return "<unknown>";
	}
}

std::vector<std::string> KernelWriter::ProcessStatement(stmt_ty stmt)
{
	_statements.clear();
	HybridPythonResult hpr = HybridPython_ExpressStatement(_hybridizer, stmt);
	if (hpr != HybridPythonResult::SUCCESS)
	{
		// The Transcoder reports by return code and pushes nothing, so without
		// this the failure reaches Python as a bare number.
		char buffer[256];
		::snprintf(buffer, sizeof(buffer),
		           "could not express %s statement at line %d (result %d: %s)",
		           StatementKindName(stmt),
		           stmt == nullptr ? -1 : stmt->lineno,
		           (int)hpr,
		           PythonException(hpr).what());
		PushError(buffer);
		throw hpr;
	}

	return _statements;
}

#pragma region Symbol management

// https://docs.python.org/3.6/library/functions.html
PyObject* KernelWriter::GetGlobalValue(const char* symbol)
{
	if (symbol == nullptr)
		return nullptr;
	// `range` is the writer's own special case in GetSymbolType, and a callable
	// of any kind is a function whose name belongs to GetSymbolMap -- it maps
	// it to __devicefunction_<name> and queues the body for transcoding.
	if (::strcmp(symbol, "range") == 0)
		return nullptr;

	PyObject* value = GlobalNamed(symbol);
	if (value == nullptr)
		return nullptr;
	if (PyCallable_Check(value))
		return nullptr;
	return value;
}

HybType* KernelWriter::GetSymbolType(std::string symbol)
{
	auto found = _symbols.find(symbol);
	if (found != _symbols.end()) return (*found).second;

	// test symbols from arguments of function
	for (int k = 0; k < _currentFunction->args.size(); ++k)
	{
		if (symbol == _currentFunction->args.args[k].name)
			return _currentFunction->args.args[k].type;
	}

	// test from globals -- which was a linear scan over a std::map keyed by
	// the very string it kept comparing against.
	PyObject* global = GlobalNamed(symbol.c_str());
	if (global != nullptr)
		return _currentFunction->hurd.GetType(global);

	if (symbol == "range") return _currentFunction->hurd.GetType("void");
	
	return nullptr;
}

#pragma endregion

void KernelWriter::AppendStatement(const char* line)
{
	// TODO: fancy indenting ??
	_statements.push_back(line);
}

const char* KernelWriter::GetSymbolMap(const char* symbol)
{
	// Is it a function, defined in the module the function being transcoded is
	// written in? This used to be a linear scan over a std::map keyed by the
	// very string it kept comparing against, and the map was a snapshot of the
	// kernel's module -- so a device function's own callees were looked for in
	// the wrong place.
	PyObject* global = GlobalNamed(symbol);
	if ((global != nullptr) && PyFunction_Check(global))
	{
		auto found = _kernelFunctions.find(global);
		if (found != _kernelFunctions.end())
			return found->second->getname().c_str();

		DeviceFunction* cdf = new DeviceFunction();
		cdf->function = global;
		cdf->setname(DeviceFunctionName(symbol));
		_kernelFunctions[global] = cdf;
		_functionsToProcess.push_back(cdf);
		return cdf->getname().c_str();
	}

	// TODO : global functions

	// don't map
	return symbol;
}

static std::string UNICODE_TO_STRING(PyObject* o)
{
	char buffer[1024];
	switch (PyUnicode_KIND(o))
	{
	case PyUnicode_Kind::PyUnicode_1BYTE_KIND:
	{
		::memcpy(buffer, (const char*)PyUnicode_1BYTE_DATA(o), (size_t)PyUnicode_GET_LENGTH(o));
		buffer[(size_t)PyUnicode_GET_LENGTH(o)] = 0;
		std::string symbol(buffer);
		return symbol;
	}
	default:
		ThrowNotImplemented();
	}
}


// min(a, b) and max(a, b): one type for both arguments and the result, so
// the call site inserts a cast where it has to. Python's min/max are
// variadic and also take an iterable; neither has a meaning here yet, so
// any other arity is refused rather than quietly reinterpreted.
static const char* TWO_ARG_COMMON_TYPE(const char* symbol, int argcount, const char** argtypes)
{
	if (argcount != 2)
		throw HybridPythonResult::INVALID_ARGUMENT;

	const char* THING = HybType::getthing()->_name.c_str();
	const char* DOUBLE = HybType::builtin<double>()->_name.c_str();
	const char* COMPLEX = HybType::builtin<complex>()->_name.c_str();

	// Ordering complex numbers is a TypeError in Python too.
	if ((::strcmp(argtypes[0], COMPLEX) == 0) || (::strcmp(argtypes[1], COMPLEX) == 0))
		throw HybridPythonResult::NOT_IMPLEMENTED;

	// Two different integer types -- a C++ int such as threadIdx.x and a
	// literal, which is a pylong -- meet as a Python int, not as a double:
	// max(i - 1, 0) is an int in Python, and is routinely used as an index.
	// Promoting it to double made the index a float, which crashed the kernel
	// with CUDA error 719 rather than reading a cell.
	const char* PYLONG = HybType::builtin<int64_t>()->_name.c_str();
	const char* CINT = HybType::builtin<int>()->_name.c_str();
	auto integral = [&](const char* t) {
		return (::strcmp(t, PYLONG) == 0) || (::strcmp(t, CINT) == 0);
	};

	const char* common = argtypes[0];
	if ((::strcmp(argtypes[0], THING) == 0) || (::strcmp(argtypes[1], THING) == 0))
		common = THING;
	else if (::strcmp(argtypes[0], argtypes[1]) == 0)
		common = argtypes[0];
	else if (integral(argtypes[0]) && integral(argtypes[1]))
		common = PYLONG;
	else
		common = DOUBLE;

	argtypes[0] = common;
	argtypes[1] = common;
	return common;
}

const char* KernelWriter::GetFunctionReturnType(const char* symbol, int argcount, const char** argtypes)
{
	#pragma region Python language builtins
	// https://docs.python.org/3.6/library/functions.html
	// TODO: accelerate !
	if (::strcmp(symbol, "abs") == 0)
	{
		if (argcount != 1)
			throw HybridPythonResult::INVALID_ARGUMENT;
		// set expected argument types
		return argtypes[0];
	}
	else if (::strcmp(symbol, "ascii") == 0)
	{
		// TODO: implement strings first
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "bin") == 0)
	{
		// TODO: implement strings first
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "bool") == 0)
	{
		return HybType::builtin<bool>()->_name.c_str();
	}
	else if (::strcmp(symbol, "bytearray") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "bytes") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "callable") == 0)
	{
		// TODO: implement strings first
		return HybType::builtin<bool>()->_name.c_str();
	}
	else if (::strcmp(symbol, "compile") == 0)
	{
		// wel.... not sure support is on tracks for this...
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "complex") == 0)
	{
		if (argcount != 2)
			throw HybridPythonResult::INVALID_ARGUMENT;
		argtypes[0] = HybType::builtin<double>()->_name.c_str();
		argtypes[1] = HybType::builtin<double>()->_name.c_str();
		return HybType::builtin<complex>()->_name.c_str();
	}
	else if (::strcmp(symbol, "delattr") == 0)
	{
		return HybType::builtin<void>()->_name.c_str();
	}
	else if (::strcmp(symbol, "dict") == 0)
	{
		// TODO: support dictionary
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "dir") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "divmod") == 0)
	{
		// TODO: return pairs
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "enumerate") == 0)
	{
		// return enumerables
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "eval") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "exec") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "filter") == 0)
	{
		// need iterator support
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "float") == 0)
	{
		if (argcount != 1)
			throw HybridPythonResult::INVALID_ARGUMENT;
		// set expected argument types
		return HybType::builtin<double>()->_name.c_str();
	}
	else if (::strcmp(symbol, "format") == 0)
	{
		// TODO : string support
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "frozenset") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "getattr") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "globals") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "hasattr") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "hash") == 0)
	{
		return HybType::builtin<int64_t>()->_name.c_str();
	}
	else if (::strcmp(symbol, "help") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "hex") == 0)
	{
		// TODO : string support
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "id") == 0)
	{
		return HybType::builtin<int64_t>()->_name.c_str();
	}
	else if (::strcmp(symbol, "input") == 0)
	{
		// will ever ?
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "int") == 0)
	{
		return HybType::builtin<int64_t>()->_name.c_str();
	}
	else if (::strcmp(symbol, "isinstance") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "issubclass") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "iter") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "len") == 0)
	{
		return HybType::builtin<int64_t>()->_name.c_str();
	}
	else if (::strcmp(symbol, "list") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "locals") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "map") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "max") == 0)
	{
		return TWO_ARG_COMMON_TYPE(symbol, argcount, argtypes);
	}
	else if (::strcmp(symbol, "memoryview") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "min") == 0)
	{
		return TWO_ARG_COMMON_TYPE(symbol, argcount, argtypes);
	}
	else if (::strcmp(symbol, "next") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "object") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "oct") == 0)
	{
		// TODO : string support
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "open") == 0)
	{
		// will ever ?
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "ord") == 0)
	{
		// TODO : string support
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "pow") == 0)
	{
		// well, 10**2 is int and 10**-1 is float => seriously !!!
		if (argcount == 3)
			return HybType::builtin<int64_t>()->_name.c_str();
		if (argcount == 2)
		{
			if ((::strcmp (argtypes[0], HybType::builtin<complex>()->_name.c_str()) == 0) ||
				(::strcmp (argtypes[1], HybType::builtin<complex>()->_name.c_str()) == 0))
				return HybType::builtin<complex>()->_name.c_str();
			else
				return HybType::builtin<double>()->_name.c_str();
		}
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "print") == 0)
	{
		// hybpython::builtin_print forwards to printf, so the argument types
		// are whatever the caller passed and the result is nothing.
		return "void";
	}
	else if (::strcmp(symbol, "open") == 0)
	{
		// ??
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "property") == 0)
	{
		// ??
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "range") == 0)
	{
		// ??
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "repr") == 0)
	{
		// ??
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "reversed") == 0)
	{
		// ??
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "round") == 0)
	{
		if (argcount == 1)
			return HybType::builtin<int64_t>()->_name.c_str();
		return argtypes[0];
	}
	else if (::strcmp(symbol, "set") == 0)
	{
		// ??
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "setattr") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "slice") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "sorted") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "str") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "sum") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "super") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "tuple") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "type") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "vars") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	else if (::strcmp(symbol, "zip") == 0)
	{
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	#pragma endregion


	std::string functionname;
	std::string functionholdername;

	// Resolved before the lookup, because the map is keyed by the function
	// itself. A name that resolves to nothing is refused in the else branch
	// below, which is where a forgotten import arrives.
	PyObject* func = GlobalNamed(symbol);

	auto found = (func == nullptr) ? _kernelFunctions.end()
		: _kernelFunctions.find(func);
	if (found != _kernelFunctions.end())
	{
		DeviceFunction* foundfunc = found->second;
		// The entry is created the first time a call to the function is seen,
		// and its parameters are only filled in later, when its body is
		// transcoded. So an empty parameter list here means "not known yet",
		// not "takes nothing" -- and reading argtypes from it, as this loop
		// used to do unconditionally, walked off the end of an empty vector
		// whenever the same device function was called twice from one kernel.
		// A function calling itself. MSL has no recursion, and the Metal
		// compiler does not say so: it compiled this into a wrong answer.
		if (foundfunc == _currentFunction)
		{
			const char* why = RefusedWhy(_dialect, "recursion");
			if (why != nullptr)
				throw new PythonException(HybridPythonResult::NOT_IMPLEMENTED,
					std::string("recursion (") + symbol + " calls itself) on the " +
					_dialect->name + " target: " + why);
		}
		const int declared = foundfunc->args.size();
		if ((declared == 0) && (argcount > 0))
		{
			for (int k = 0; k < argcount; ++k)
				argtypes[k] = HybType::getthing()->_name.c_str();
		}
		else
		{
			const int required = foundfunc->args.required();
			if ((argcount > declared) || (argcount < required))
			{
				char detail[256];
				::snprintf(detail, 256, "%s takes %d to %d arguments, called with %d",
					symbol, required, declared, argcount);
				throw new PythonException(HybridPythonResult::ARGUMENT_COUNT_MISMATCH, detail);
			}
			for (int k = 0; k < argcount; ++k)
			{
				argtypes[k] = foundfunc->args.args[k].type->_name.c_str();
			}
		}
		functionname = foundfunc->getname();
		functionholdername = foundfunc->holdertypename;
	}
	else
	{
		if (func == nullptr)
			// Named, because this is where a call to something the module does
			// not have arrives, and it used to arrive as the bare code 3. The
			// expression and attribute paths through Transcoder::GetType say
			// which name they could not see; a *call* -- the commonest way to
			// hit this, by forgetting an import -- did not.
			throw new PythonException(HybridPythonResult::UNKNOWN_SYMBOL_TYPE,
				std::string("'") + symbol + "' is called here but is not a name "
				"this kernel can see -- a local, a parameter, or something "
				"imported in the module the function is written in");
		if (PyObject_HasAttrString(func, HYBRID_CUDA_INTRINSIC_FUNCTION_ATTR_NAME) ||
			PyObject_HasAttrString(func, HYBRID_CUDA_INTRINSIC_CONSTANT_ATTR_NAME))
		{
			// An intrinsic needs a return type, and it comes from the return
			// annotation of the function named by __hybrid_cuda__func__.
			//
			// Three lookups in a row went unchecked here, each feeding the
			// next. Declaring an intrinsic with only the attribute whose name
			// says what it is for -- __hybrid_cuda__intrinsic_function__, set
			// to the C++ name -- left __hybrid_cuda__func__ absent, so the
			// first lookup returned null and the second dereferenced it. A
			// segmentation fault, from the obvious way to use the documented
			// attribute. The convention needs two attributes and said so
			// nowhere, which is also why src/hybridizer/intrinsics.py now ships a decorator that
			// sets both.
			PyObject* funcObject = PyObject_GetAttrString(func, HYBRID_CUDA_FUNC_ATTR_NAME);
			if (funcObject == nullptr)
			{
				PyErr_Clear();
				throw new PythonException(
					HybridPythonResult::INTRINSIC_FUNCTION_UNKNOWN_RETURN_TYPE,
					std::string("'") + symbol + "' carries " +
					HYBRID_CUDA_INTRINSIC_FUNCTION_ATTR_NAME + " but not " +
					HYBRID_CUDA_FUNC_ATTR_NAME + ", which is the function whose "
					"return annotation gives the type -- use hybridizer.intrinsic, "
					"which sets both");
			}

			PyObject* funcAnnotations = PyObject_GetAttrString(funcObject, "__annotations__");
			Py_DECREF(funcObject);
			if ((funcAnnotations == nullptr) || !PyDict_Check(funcAnnotations))
			{
				Py_XDECREF(funcAnnotations);
				PyErr_Clear();
				throw new PythonException(
					HybridPythonResult::INTRINSIC_FUNCTION_UNKNOWN_RETURN_TYPE,
					std::string("the function behind the intrinsic '") + symbol +
					"' has no annotations to read a return type from");
			}

			// Borrowed from the annotations dict, which is held until below.
			PyObject* returnType = PyDict_GetItemString(funcAnnotations, "return");
			if ((returnType == nullptr) || (returnType == Py_None))
			{
				const bool annotated = (returnType == Py_None);
				Py_DECREF(funcAnnotations);
				if (annotated)
					return "void";   // `-> None`, which is what a barrier returns
				throw new PythonException(
					HybridPythonResult::INTRINSIC_FUNCTION_UNKNOWN_RETURN_TYPE,
					std::string("the intrinsic '") + symbol + "' has no return "
					"annotation; write `-> None` for one that returns nothing");
			}

			PyObject* typequalname = PyObject_GetAttrString(returnType, "__qualname__");
			Py_DECREF(funcAnnotations);
			if ((typequalname == nullptr) || !PyUnicode_Check(typequalname))
			{
				Py_XDECREF(typequalname);
				PyErr_Clear();
				throw new PythonException(
					HybridPythonResult::INTRINSIC_FUNCTION_UNKNOWN_RETURN_TYPE,
					std::string("the return annotation of the intrinsic '") + symbol +
					"' is not a type with a name");
			}
			const std::string strname = UNICODE_TO_STRING(typequalname);
			Py_DECREF(typequalname);
			return HybType::forge(strname)->_name.c_str(); // forge the type to store its name in a string...
		}

		// if not found, insert it !
		DeviceFunction* cdf = new DeviceFunction();
		cdf->function = func;
		cdf->setname(functionname = DeviceFunctionName(symbol));
		functionholdername = cdf->holdertypename;
		_kernelFunctions[func] = cdf;

		_functionsToProcess.push_back(cdf);

		// all expected args are thing, for now... ; though should have a map from symbol...
		for (int k = 0; k < argcount; ++k)
		{
			argtypes[k] = HybType::getthing()->_name.c_str();
		}
	}
	// in this implementation, all functions return python <thing>.
	// TODO: unless specified otherwise in annotation => or builtin functions
	// return type is defined at function prototype declaration

	std::string forgedreturntype = functionholdername + std::string("::return_t");
	return HybType::forge(forgedreturntype)->_name.c_str(); // forge the type to store its name in a string...
}

// The names of a function's positional parameters, for resolving a keyword
// argument to a slot. Read off the code object rather than off the transcoded
// signature, because the signature is only filled in when the function's body
// is transcoded -- which happens after every call site in the caller has
// already been seen. co_varnames begins with the positional parameters, and
// co_argcount says how many there are; both have been stable across every
// version this front-end supports.
const char* KernelWriter::GetParameterName(const char* symbol, int index)
{
	if ((symbol == nullptr) || (index < 0))
		return nullptr;

	// Keyed by the function, like _kernelFunctions: two helper modules may
	// each define a `scale` with different parameter names, and a cache keyed
	// by the name alone would answer for whichever was transcoded first.
	PyObject* g = GlobalNamed(symbol);
	if (g == nullptr)
		return nullptr;

	auto cached = _parameterNames.find(g);
	if (cached == _parameterNames.end())
	{
		std::vector<std::string> names;

		{
			PyObject* code = PyObject_GetAttrString(g, "__code__");
			if (code == nullptr)
				PyErr_Clear();
			else
			{
				PyObject* varnames = PyObject_GetAttrString(code, "co_varnames");
				PyObject* argcount = PyObject_GetAttrString(code, "co_argcount");
				if ((varnames != nullptr) && (argcount != nullptr) &&
					PyTuple_Check(varnames) && PyLong_Check(argcount))
				{
					const long n = PyLong_AsLong(argcount);
					for (long k = 0; (k < n) && (k < PyTuple_Size(varnames)); ++k)
					{
						// Borrowed reference; TO_STRING copies.
						PyObject* item = PyTuple_GetItem(varnames, (Py_ssize_t)k);
						if ((item == nullptr) || !PyUnicode_Check(item))
						{
							PyErr_Clear();
							break;
						}
						names.push_back(TO_STRING(item));
					}
				}
				else
					PyErr_Clear();
				Py_XDECREF(argcount);
				Py_XDECREF(varnames);
				Py_DECREF(code);
			}
		}

		cached = _parameterNames.insert(std::make_pair(g, names)).first;
	}

	if (index >= (int)(cached->second.size()))
		return nullptr;
	return cached->second[index].c_str();
}

const char* KernelWriter::InferType(InferenceKind infer, const char* left, const char* right)
{
	// TODO: unless specified otherwise in annotation
	return HybType::getthing()->_name.c_str();
}

void KernelWriter::DefineFunctionReturn(const char* returntype)
{
	if (_currentFunction == &_globalFunction)
		throw HybridPythonResult::GLOBAL_FUNCTION_SHOULD_RETURN_VOID;

	((DeviceFunction*)_currentFunction)->returntype = HybType::forge(returntype);
}

#pragma region JSON serialization

#include "nlohmann/json.hpp"

nlohmann::json TO_JSON(stmt_ty statement);
nlohmann::json TO_JSON(expr_ty expression);
nlohmann::json TO_JSON(slice_ty slice);
nlohmann::json TO_JSON(cmpop_ty op);
nlohmann::json TO_JSON(operator_ty op);
nlohmann::json TO_JSON(boolop_ty op);
nlohmann::json TO_JSON(unaryop_ty op);
nlohmann::json TO_JSON(expr_context_ty op);
nlohmann::json TO_JSON(arguments_ty op);
nlohmann::json TO_JSON(arg_ty op);

nlohmann::json TO_JSON(PyObject* obj);

template<typename T>
nlohmann::json TO_JSON(asdl_seq* seq)
{
	if (seq == nullptr) return "<nullptr>";

	nlohmann::json j;
	for (int k = 0; k < seq->size; ++k)
	{
		j.push_back(TO_JSON((T)(seq->elements[k])));
	}
	return j;
}

template<typename T>
nlohmann::json TO_JSON(asdl_int_seq* seq)
{
	if (seq == nullptr) return "<nullptr>";

	nlohmann::json j;
	for (int k = 0; k < seq->size; ++k)
	{
		j.push_back(TO_JSON((T)(seq->elements[k])));
	}
	return j;
}

nlohmann::json TO_JSON(PyObject* obj)
{
	if (obj == nullptr) return "<nullptr>";

	nlohmann::json j;
	if (PyLong_Check(obj))
		j["long"] = PyLong_AsLongLong(obj);
	else if (PyFloat_Check(obj))
		j["float"] = PyLong_AsLongLong(obj);
	else if (PyUnicode_Check(obj))
		j["str"] = KernelWriter::TO_STRING(obj);
	else if (obj == Py_None)
		j["none"] = "<none>";
	else
		ThrowNotImplemented();
	return j;
}
nlohmann::json TO_JSON(arg_ty op)
{
	if (op == nullptr) return "<nullptr>";

	nlohmann::json j;

	j["annotation"] = TO_JSON(op->annotation);
	j["arg"] = KernelWriter::TO_STRING(op->arg);
	j["lineno"] = op->lineno;
	j["col_offset"] = op->col_offset;

	return j;
}

nlohmann::json TO_JSON(expr_context_ty ctx)
{
	switch (ctx)
	{
	case expr_context_ty::Load: return "Load";
	case expr_context_ty::Store: return "Store";
	case expr_context_ty::Del: return "Del";
	case expr_context_ty::AugLoad: return "AugLoad";
	case expr_context_ty::AugStore: return "AugStore";
	case expr_context_ty::Param: return "Param";
	default:
		ThrowNotImplemented();
	}
}

nlohmann::json TO_JSON(arguments_ty op)
{
	if (op == nullptr) return "<nullptr>";

	nlohmann::json j;

	j["args"] = TO_JSON<arg_ty>(op->args);
	j["defaults"] = TO_JSON<expr_ty>(op->defaults);
	j["kwargs"] = TO_JSON(op->kwarg);
	j["vararg"] = TO_JSON(op->vararg);

	return j;
}

nlohmann::json TO_JSON(cmpop_ty op)
{
	switch (op)
	{
	case cmpop_ty::Eq: return "==";
	case cmpop_ty::Gt: return ">";
	case cmpop_ty::GtE: return ">=";
	case cmpop_ty::In: return "in";
	case cmpop_ty::Is: return "is";
	case cmpop_ty::IsNot: return "is not";
	case cmpop_ty::Lt: return "<";
	case cmpop_ty::LtE: return "<=";
	case cmpop_ty::NotEq: return "!=";
	case cmpop_ty::NotIn: return "not in";
	default: ThrowNotImplemented();
	}
}

nlohmann::json TO_JSON(boolop_ty op)
{
	switch (op)
	{
	case boolop_ty::And: return "&&";
	case boolop_ty::Or: return "||";
	default: ThrowNotImplemented();
	}
}

nlohmann::json TO_JSON(unaryop_ty op)
{
	switch (op)
	{
	case unaryop_ty::Not: return "!";
	case unaryop_ty::Invert: return "~"; // ??
	case unaryop_ty::UAdd: return "+";
	case unaryop_ty::USub: return "-";
	default: ThrowNotImplemented();
	}
}

nlohmann::json TO_JSON(operator_ty op)
{
	switch (op)
	{
		case operator_ty::Add: return "+"; 
		case operator_ty::Sub: return "-";
		case operator_ty::Mult: return "*";
		case operator_ty::MatMult: return "@";
		case operator_ty::Div: return "/";
		case operator_ty::Mod: return "%";
		case operator_ty::Pow: return "**";
		case operator_ty::LShift: return "<<";
		case operator_ty::RShift: return ">>";
		case operator_ty::BitOr: return "|";
		case operator_ty::BitXor: return "^";
		case operator_ty::BitAnd: return "&";
		case operator_ty::FloorDiv: return "//";
		default:
			ThrowNotImplemented();
	}
}

nlohmann::json TO_JSON(stmt_ty statement)
{
	if (statement == nullptr) return "<nullptr>";

	nlohmann::json j;
	j["kind"] = statement->kind;
	j["lineno"] = statement->lineno;
	switch (statement->kind)
	{
	case _stmt_kind::AsyncFor_kind:
		ThrowNotImplemented();
	case _stmt_kind::AsyncFunctionDef_kind:
		ThrowNotImplemented();
	case _stmt_kind::AsyncWith_kind:
		ThrowNotImplemented();
	case _stmt_kind::AnnAssign_kind:
		j["AnnAssign"]["annotation"] = TO_JSON(statement->v.AnnAssign.annotation);
		j["AnnAssign"]["simple"] = statement->v.AnnAssign.simple;
		j["AnnAssign"]["target"] = TO_JSON(statement->v.AnnAssign.target);
		j["AnnAssign"]["value"] = TO_JSON(statement->v.AnnAssign.value);
		break;
	case _stmt_kind::Nonlocal_kind:
		ThrowNotImplemented();
	case _stmt_kind::Try_kind:
		ThrowNotImplemented();
	case _stmt_kind::Assert_kind:
		j["Assert"]["msg"] = TO_JSON(statement->v.Assert.msg);
		j["Assert"]["test"] = TO_JSON(statement->v.Assert.test);
		break;
	case _stmt_kind::Assign_kind:
		j["Assign"]["targets"] = TO_JSON<expr_ty>(statement->v.Assign.targets);
		j["Assign"]["value"] = TO_JSON(statement->v.Assign.value);
		break;
	case _stmt_kind::AugAssign_kind:
		j["AugAssign"]["targets"] = TO_JSON(statement->v.AugAssign.target);
		j["AugAssign"]["value"] = TO_JSON(statement->v.AugAssign.value);
		j["AugAssign"]["op"] = TO_JSON(statement->v.AugAssign.op);
		break;
	case _stmt_kind::Delete_kind:
		j["Delete"]["targets"] = TO_JSON<expr_ty>(statement->v.Delete.targets);
		break;
	case _stmt_kind::Expr_kind:
		j["Expr"]["value"] = TO_JSON(statement->v.Expr.value);
		break;
	case _stmt_kind::For_kind:
		j["For"]["body"] = TO_JSON<stmt_ty>(statement->v.For.body);
		j["For"]["iter"] = TO_JSON(statement->v.For.iter);
		j["For"]["orelse"] = TO_JSON<stmt_ty>(statement->v.For.orelse);
		j["For"]["target"] = TO_JSON(statement->v.For.target);
		break;
	case _stmt_kind::FunctionDef_kind:
		j["FunctionDef"]["args"] = TO_JSON(statement->v.FunctionDef.args);
		j["FunctionDef"]["body"] = TO_JSON<stmt_ty>(statement->v.FunctionDef.body);
		// TODO : statement->v.FunctionDef.decorator_list
		j["FunctionDef"]["name"] = KernelWriter::TO_STRING(statement->v.FunctionDef.name);
		j["FunctionDef"]["returns"] = TO_JSON(statement->v.FunctionDef.returns);
		break;
	case _stmt_kind::If_kind:
		j["If"]["body"] = TO_JSON<stmt_ty>(statement->v.If.body);
		j["If"]["orelse"] = TO_JSON<stmt_ty>(statement->v.If.orelse);
		j["If"]["test"] = TO_JSON(statement->v.If.test);
		break;
	case _stmt_kind::Return_kind:
		j["Return"]["value"] = TO_JSON(statement->v.Return.value);
		break;
	case _stmt_kind::While_kind:
		j["While"]["body"] = TO_JSON<stmt_ty>(statement->v.While.body);
		j["While"]["orelse"] = TO_JSON<stmt_ty>(statement->v.While.orelse);
		j["While"]["test"] = TO_JSON(statement->v.While.test);
		break;
	case _stmt_kind::Continue_kind:
	case _stmt_kind::Pass_kind:
	case _stmt_kind::Break_kind:
		break;
	case _stmt_kind::Global_kind:
	case _stmt_kind::ImportFrom_kind:
	case _stmt_kind::Import_kind:
	case _stmt_kind::Raise_kind:
	case _stmt_kind::ClassDef_kind:
	case _stmt_kind::With_kind:
	default:
		ThrowNotImplemented();
	}
	return j;
}

nlohmann::json TO_JSON(slice_ty slice)
{
	if (slice == nullptr) return "<nullptr>";

	nlohmann::json j;
	j["kind"] = slice->kind;
	switch (slice->kind)
	{
	case _slice_kind::ExtSlice_kind:
		ThrowNotImplemented();
	case _slice_kind::Index_kind:
		j["Index"]["value"] = TO_JSON(slice->v.Index.value);
		break;
	case _slice_kind::Slice_kind:
		j["Slice"]["lower"] = TO_JSON(slice->v.Slice.lower);
		j["Slice"]["upper"] = TO_JSON(slice->v.Slice.upper);
		j["Slice"]["step"] = TO_JSON(slice->v.Slice.step);
		break;
	}
	return j;
}

nlohmann::json TO_JSON(expr_ty expression)
{
	if (expression == nullptr) return "<nullptr>";

	nlohmann::json j;
	j["kind"] = expression->kind;
	j["lineno"] = expression->lineno;
	j["col_offset"] = expression->col_offset;

	switch (expression->kind)
	{
		case _expr_kind::BoolOp_kind:
			j["BoolOp"]["op"] = TO_JSON(expression->v.BoolOp.op);
			j["BoolOp"]["values"] = TO_JSON<expr_ty>(expression->v.BoolOp.values);
			break;
		case _expr_kind::BinOp_kind:
			j["BinOp"]["op"] = TO_JSON(expression->v.BinOp.op);
			j["BinOp"]["left"] = TO_JSON(expression->v.BinOp.left);
			j["BinOp"]["right"] = TO_JSON(expression->v.BinOp.right);
			break;
		case _expr_kind::UnaryOp_kind:
			j["UnaryOp"]["op"] = TO_JSON(expression->v.UnaryOp.op);
			j["UnaryOp"]["operand"] = TO_JSON(expression->v.UnaryOp.operand);
			break;
			case _expr_kind::Lambda_kind:
				ThrowNotImplemented();
		case _expr_kind::IfExp_kind:
			j["IfExpr"]["body"] = TO_JSON(expression->v.IfExp.body);
			j["IfExpr"]["orelse"] = TO_JSON(expression->v.IfExp.orelse);
			j["IfExpr"]["test"] = TO_JSON(expression->v.IfExp.test);
			break;
		case _expr_kind::Compare_kind:
			j["Compare"]["left"] = TO_JSON(expression->v.Compare.left);
			j["Compare"]["comparators"] = TO_JSON<expr_ty>(expression->v.Compare.comparators);
			j["Compare"]["ops"] = TO_JSON<cmpop_ty>(expression->v.Compare.ops);
			break;
		case _expr_kind::Call_kind:
			j["Call"]["args"] = TO_JSON<expr_ty>(expression->v.Call.args);
			j["Call"]["func"] = TO_JSON(expression->v.Call.func);
			// TODO expression->v.Call.keywords);
			break;
		case _expr_kind::Num_kind:
			j["Num"]["n"] = TO_JSON(expression->v.Num.n);
			break;
		case _expr_kind::Str_kind:
			j["Str"]["s"] = TO_JSON(expression->v.Str.s);
			break;
		case _expr_kind::Attribute_kind:
			j["Attribute"]["attr"] = TO_JSON(expression->v.Attribute.attr);
			j["Attribute"]["ctx"] = TO_JSON(expression->v.Attribute.ctx);
			j["Attribute"]["value"] = TO_JSON(expression->v.Attribute.value);
			break;
		case _expr_kind::Subscript_kind:
			j["Subscript"]["ctx"] = TO_JSON(expression->v.Subscript.ctx);
			j["Subscript"]["slice"] = TO_JSON(expression->v.Subscript.slice);
			j["Subscript"]["value"] = TO_JSON(expression->v.Subscript.value);
			break;
		case _expr_kind::Name_kind:
			j["Name"]["ctx"] = TO_JSON(expression->v.Name.ctx);
			j["Name"]["id"] = TO_JSON(expression->v.Name.id);
			break;
		case _expr_kind::Constant_kind:
			j["Constant"]["value"] = TO_JSON(expression->v.Constant.value);
			break;
		case _expr_kind::Dict_kind:
		case _expr_kind::Set_kind:
		case _expr_kind::ListComp_kind:
		case _expr_kind::SetComp_kind:
		case _expr_kind::DictComp_kind:
		case _expr_kind::GeneratorExp_kind:
		case _expr_kind::Yield_kind:
		case _expr_kind::List_kind:
		case _expr_kind::Tuple_kind:
		case _expr_kind::Starred_kind:
		case _expr_kind::Await_kind:
		case _expr_kind::YieldFrom_kind:
		case _expr_kind::FormattedValue_kind:
		case _expr_kind::JoinedStr_kind:
		case _expr_kind::Bytes_kind:
		case _expr_kind::NameConstant_kind:
		case _expr_kind::Ellipsis_kind:
				ThrowNotImplemented();
	}
	return j;
}

std::string JSONSerialize(stmt_ty statement)
{
	nlohmann::json j = TO_JSON(statement);

	return j.dump();
}

#pragma endregion

// TypeHurd (KernelFunctions.h): was CUDAKernel.cpp, alone in a file of its own.
#pragma region thing implementation

HybType* TypeHurd::GetType(PyObject* po)
{
	return HybType::forge(po->ob_type->tp_name);
}

HybType* TypeHurd::GetType(std::string name)
{
	return HybType::forge(name);
}

#pragma endregion
