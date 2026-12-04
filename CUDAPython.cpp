// LINKING ISSUE !! 
// >>> import hybridcuda
// Fatal Python error : PyThreadState_Get: no current thread

#include "ImportPython.h"
#ifndef PYTHON_27

#include "Transcoder/CUDAKernelWriter.h"
#include "Transcoder/Hybridizer.h"

#include "Transcoder/HybridPythonResult.h"

#include <cuda.h> // cuda driver

// The marshaller assembles a variable-rank numpyndarray as bytes.
#include <algorithm>
#include <climits>
#include <cstring>
#include <vector>

PyObject* HybridCUDAError;

// Every entry point caught `HybridPythonResult` only, but ThrowNotImplemented
// throws `new PythonException(...)` -- a pointer nothing caught, so any
// unsupported construct ended the interpreter with std::terminate instead of
// raising. These helpers turn whatever escapes into a Python exception and
// attach the breadcrumbs CUDAKernelWriter::ERROR_STACK collected on the way up.
//
// Directive: a CPython extension must not let an exception cross the module
// boundary. If you add an entry point, give it the same three catch clauses.
// For the call sites that already formatted their own message.
static PyObject* SetHybridErrorRaw(const std::string& message_in)
{
	std::string message(message_in);

	const std::string trace = CUDAKernelWriter::DrainErrorStack();
	if (!trace.empty())
	{
		message += "\n  at: ";
		message += trace;
	}

	PyErr_SetString(PyExc_RuntimeError, message.c_str());
	return nullptr;
}

static PyObject* SetHybridError(const char* where, const std::string& detail)
{
	std::string message(where);
	message += ": ";
	message += detail.empty() ? "no detail" : detail;

	const std::string trace = CUDAKernelWriter::DrainErrorStack();
	if (!trace.empty())
	{
		message += "\n  at: ";
		message += trace;
	}

	PyErr_SetString(PyExc_RuntimeError, message.c_str());
	return nullptr;
}

// A dict entry from a C++ string. PyDict_SetItemString does not steal, so the
// PyDict_SetItemString(d, k, PyUnicode_FromString(...)) this replaces leaked
// one string per call -- the whole PTX, on every cudajitcode. errors="replace"
// because a compiler log is not promised to be UTF-8, and a null value handed
// to PyDict_SetItemString is a crash rather than an exception.
static bool SetDictString(PyObject* dict, const char* key, const std::string& value)
{
	PyObject* text = PyUnicode_DecodeUTF8(value.c_str(), (Py_ssize_t)value.size(), "replace");
	if (text == nullptr)
		return false;
	const int rc = PyDict_SetItemString(dict, key, text);
	Py_DECREF(text);
	return rc == 0;
}

// "what failed: CUDA_ERROR_NAME (CUresult n)". Every driver failure used to be
// reported as a fixed sentence with the code thrown away.
static PyObject* SetCudaError(const char* what, CUresult cures, const char* hint = nullptr)
{
	const char* name = nullptr;
	if ((::cuGetErrorName(cures, &name) != CUDA_SUCCESS) || (name == nullptr))
		name = "unknown error";
	if ((hint == nullptr) && ((cures == CUDA_ERROR_INVALID_CONTEXT) ||
		(cures == CUDA_ERROR_NOT_INITIALIZED)))
		hint = "there is no CUDA context on this thread -- call hybridcuda.initcuda() first, "
			"and launch from the thread that called it";
	if (hint != nullptr)
		PyErr_Format(PyExc_RuntimeError, "%s: %s (CUresult %d); %s", what, name, (int)cures, hint);
	else
		PyErr_Format(PyExc_RuntimeError, "%s: %s (CUresult %d)", what, name, (int)cures);
	return nullptr;
}

#define HYB_CATCH_ALL(where)                                                   \
	catch (PythonException* ex)                                                \
	{                                                                          \
		const std::string detail = (ex == nullptr) ? "null exception"           \
		                                           : std::string(ex->what());  \
		delete ex;                                                             \
		return SetHybridError(where, detail);                                  \
	}                                                                          \
	catch (const PythonException& ex)                                          \
	{                                                                          \
		return SetHybridError(where, ex.what());                               \
	}                                                                          \
	catch (const std::exception& ex)                                           \
	{                                                                          \
		return SetHybridError(where, ex.what());                               \
	}                                                                          \
	catch (...)                                                                \
	{                                                                          \
		/* A raw throw carries no message -- most of them here are a bare      \
		 * HybridPythonResult enum. But whatever threw often pushed a precise  \
		 * message onto the error stack on its way out, and that message is    \
		 * the answer: calling the exception unknown while printing the real   \
		 * reason on the next line told the reader the opposite of the truth.  \
		 * Drained here, so the Raw form adds no second copy under "at:".      */ \
		const std::string pushed = CUDAKernelWriter::DrainErrorStack();        \
		return SetHybridErrorRaw(std::string(where) + ": " + (pushed.empty()  \
			? std::string("a C++ exception carrying no message") : pushed));   \
	}

// https://docs.python.org/3.6/c-api/arg.html#c.PyArg_ParseTuple
static PyObject* hybridcuda_version(PyObject * self, PyObject *args)
{
	//const char *command;
	int res = 42;

	//if (!PyArg_ParseTuple(args, "s", &command))
	//	return NULL;

	return PyLong_FromLong(res);
}

// The dialect a `target` keyword names, CUDA when there is none. Null, with
// the Python exception set, for a name this build does not know: refused here,
// before anything is transcoded, rather than as a compile error later.
static const TargetDialect* DialectArgument(PyObject* target)
{
	if (target == nullptr || target == Py_None)
		return DefaultDialect();
	if (!PyUnicode_Check(target))
	{
		PyErr_SetString(PyExc_TypeError, "target must be a str, such as \"cuda\"");
		return nullptr;
	}
	const char* name = PyUnicode_AsUTF8(target);
	if (name == nullptr)
		return nullptr;
	const TargetDialect* dialect = DialectNamed(name);
	if (dialect == nullptr)
		PyErr_Format(PyExc_ValueError, "unknown target '%s'; this build knows: %s",
			name, KnownDialectNames().c_str());
	return dialect;
}

// processfunction(function, target="cuda")
static PyObject* hybridcuda_processfunction(PyObject* self, PyObject* args, PyObject* kwargs)
{
	static const char* keywords[] = { "function", "target", nullptr };
	PyObject* method;
	PyObject* target = nullptr;
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O:processfunction",
			const_cast<char**>(keywords), &method, &target))
		return nullptr;
	const TargetDialect* dialect = DialectArgument(target);
	if (dialect == nullptr)
		return nullptr;

	try
	{
		// The kernel's names resolve against its own module, not the caller's.
		KernelGlobalsScope scope(method);
		PyObject* kernel = CUDAKernelWriter::BuildModule(method, dialect);

		return kernel;
	}
	catch (HybridPythonResult er)
	{
		char buffer[1024];
		::snprintf(buffer, 1024, "EXCEPTION in PROCESS FUNCTION : (%d)", er);
		SetHybridErrorRaw(buffer);
		return nullptr;
	}
	HYB_CATCH_ALL("processfunction")
	/*
	if (nullptr == kernel)
		return Py_None;
	else
		return PyLong_FromVoidPtr(kernel);
		*/
}

// processlambda(function, target="cuda")
static PyObject* hybridcuda_processlambda(PyObject* self, PyObject* args, PyObject* kwargs)
{
	static const char* keywords[] = { "function", "target", nullptr };
	PyObject* method;
	PyObject* target = nullptr;
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O:processlambda",
			const_cast<char**>(keywords), &method, &target))
		return nullptr;
	const TargetDialect* dialect = DialectArgument(target);
	if (dialect == nullptr)
		return nullptr;

	try
	{
		KernelGlobalsScope scope(method);
		PyObject* result = CUDAKernelWriter::BuildLambda(method, dialect);

		return result;
	}
	catch (HybridPythonResult er)
	{
		char buffer[1024];
		::snprintf(buffer, 1024, "EXCEPTION in PROCESS FUNCTION : (%d)", er);
		SetHybridErrorRaw(buffer);
		return nullptr;
	}
	HYB_CATCH_ALL("processlambda")
}

static PyObject* hybridcuda_disassemble(PyObject* self, PyObject* args)
{
	PyObject* method;
	if (!PyArg_ParseTuple(args, "O", &method))
		return nullptr;

	try
	{
		PyObject* result = CUDAKernelWriter::Disassemble(method);

		return result;
	}
	catch (HybridPythonResult er)
	{
		char buffer[1024];
		::snprintf(buffer, 1024, "EXCEPTION in DISASSEMBLE FUNCTION : (%d)", er);
		SetHybridErrorRaw(buffer);
		return nullptr;
	}
	HYB_CATCH_ALL("disassemble")
}


/*

DEPRECATED

*/
static PyObject* hybridcuda_processfunctionsource(PyObject* self, PyObject* args)
{
	PyObject* method;
	const char* methodsource;

	if (!PyArg_ParseTuple(args, "Os", &method, &methodsource))
		return nullptr;

	PyObject* kernel = CUDAKernelWriter::BuildModule(method, DefaultDialect());// , methodsource);
	/*
	PyObject* globals = PyFunction_GetGlobals(method);
	if (PyDict_Check(globals) == 0)
		return NULL;

	PyObject* max_iter = PyDict_GetItemString(globals, "max_iter");
	if (PyLong_Check(max_iter) == 0)
		return NULL;

	int value = PyLong_AsLong(max_iter);
	*/
	PyErr_SetString(PyExc_RuntimeError, "DEPRECATED METHOD");

	return nullptr;
}

// Directory holding the hybridcuda package, so the runtime headers can be
// found relative to it rather than at an absolute path.
static std::string ModuleDirectory()
{
	PyObject* mod = PyImport_ImportModule("hybridcuda");
	if (mod == nullptr)
	{
		PyErr_Clear();
		return std::string();
	}

	PyObject* file = PyObject_GetAttrString(mod, "__file__");
	Py_DECREF(mod);
	if (file == nullptr || !PyUnicode_Check(file))
	{
		PyErr_Clear();
		Py_XDECREF(file);
		return std::string();
	}

	const char* utf8 = PyUnicode_AsUTF8(file);
	std::string path = (utf8 == nullptr) ? std::string() : std::string(utf8);
	Py_DECREF(file);

	const size_t cut = path.find_last_of("/\\");
	return (cut == std::string::npos) ? std::string() : path.substr(0, cut);
}

static bool ReadWholeFile(const std::string& path, std::string& out)
{
	if (path.empty())
		return false;

	FILE* f = ::fopen(path.c_str(), "rb");
	if (f == nullptr)
		return false;

	if (::fseek(f, 0, SEEK_END) != 0)
	{
		::fclose(f);
		return false;
	}

	const long size = ::ftell(f);
	if (size < 0 || ::fseek(f, 0, SEEK_SET) != 0)
	{
		::fclose(f);
		return false;
	}

	out.assign((size_t)size, '\0');
	const size_t read = (size == 0) ? 0 : ::fread(&out[0], 1, (size_t)size, f);
	::fclose(f);

	if (read != (size_t)size)
		return false;

	return true;
}

// The runtime headers every kernel is compiled against, by the name the
// generated source and the headers themselves #include them by. NVRTC has no
// file system: it resolves each #include against this list.
static const char* const kRuntimeHeaders[] = {
	"hybpython.cuh",       // the switch: the target's prelude, then the core
	"hybpython.cuda.h",    // the CUDA prelude
	"hybpython.core.h",    // the Python semantics, shared by every target
};

// The directory the runtime headers are in: hybridcuda/include, or the
// directory of HYBRIDCUDA_HYBPYTHON_CUH, which names hybpython.cuh itself.
//
// This used to fopen an absolute path on the original developer's W: drive and
// never checked the result, so on any other machine fseek(nullptr) took the
// interpreter down with a segfault inside cudajitcode.
static std::string RuntimeHeaderDirectory()
{
	std::vector<std::string> candidates;

	const char* override_path = ::getenv("HYBRIDCUDA_HYBPYTHON_CUH");
	if (override_path != nullptr && *override_path != '\0')
		candidates.push_back(override_path);

	const std::string dir = ModuleDirectory();
	if (!dir.empty())
		candidates.push_back(dir + "/include/hybpython.cuh");

	std::string contents;
	for (size_t k = 0; k < candidates.size(); ++k)
	{
		if (ReadWholeFile(candidates[k], contents))
		{
			const size_t cut = candidates[k].find_last_of("/\\");
			return (cut == std::string::npos) ? std::string(".") : candidates[k].substr(0, cut);
		}
	}

	std::string tried;
	for (size_t k = 0; k < candidates.size(); ++k)
	{
		tried += "\n  ";
		tried += candidates[k];
	}
	if (tried.empty())
		tried = " (no candidate path could be formed)";

	CUDAKernelWriter::PushError(
	    "could not read hybpython.cuh; set HYBRIDCUDA_HYBPYTHON_CUH. Tried:" + tried);
	throw HybridPythonResult::NOT_IMPLEMENTED;
}

#include "CUDAJIT.h"

std::map<std::string, std::string> GetHybPythonHeaders()
{
	const std::string dir = RuntimeHeaderDirectory();

	std::map<std::string, std::string> headers;
	for (const char* name : kRuntimeHeaders)
	{
		std::string contents;
		if (!ReadWholeFile(dir + "/" + name, contents))
		{
			CUDAKernelWriter::PushError(
			    std::string("could not read ") + name + " beside hybpython.cuh, in " + dir);
			throw HybridPythonResult::NOT_IMPLEMENTED;
		}
		headers[name] = contents;
	}
	return headers;
}

// Whether this kernel is compiled with the runtime's bounds check. It is,
// unless cudajitcode was told otherwise and wrote False in the dict.
static bool KernelChecksBounds(PyObject* kernel)
{
	PyObject* flag = PyDict_GetItemString(kernel, "boundscheck");
	return (flag == nullptr) || (PyObject_IsTrue(flag) != 0);
}

// The macros that choice turns into, for NVRTC.
static std::vector<std::string> KernelDefines(PyObject* kernel)
{
	std::vector<std::string> defines;
	if (!KernelChecksBounds(kernel))
		defines.push_back("HYBPYTHON_NO_BOUNDSCHECK");
	return defines;
}

/*

import inspect
import hybridcuda
import hello_cudapython
cures = hybridcuda.initcuda()
hc = hybridcuda.processfunction(hello_cudapython.kernel)
hc = hybridcuda.cudajitcode(hc)

*/
static PyObject* hybridcuda_cudajitcode(PyObject* self, PyObject* args)
{
	PyObject* dict;
	// boundscheck, on unless said otherwise. cudajitcode(hc, False) compiles
	// the kernel with HYBPYTHON_NO_BOUNDSCHECK, and the choice is recorded
	// in the dict so that launch knows whether there is anything to read
	// back and compiles the kernel's lambdas the same way.
	int boundscheck = 1;
	if (!PyArg_ParseTuple(args, "O|p", &dict, &boundscheck))
		return NULL;

	// Every other entry point has a handler and this one had none, so anything
	// thrown here reached the C boundary and called terminate -- the
	// interpreter died with "terminate called after throwing an instance of
	// 'HybridPythonResult'" and the careful message ReadHybPython had just
	// pushed went unread. Its predecessor segfaulted on the same path; an abort
	// is not much of an improvement over that, and neither is an answer.
	try
	{
	PyObject* kernel = dict;

	// Checked, because PyDict_GetItemString on something that is not a dict
	// and PyUnicode_Check on the null a missing key answers are both a
	// segfault: cudajitcode(42) and cudajitcode({}) each ended the interpreter.
	if (!PyDict_Check(kernel))
	{
		PyErr_SetString(PyExc_TypeError, "cudajitcode: expected the dict processfunction returns");
		return nullptr;
	}

	// cuda source code is in dict["cuda"]
	PyObject* cudaString = PyDict_GetItemString(kernel, "cuda");
	if ((cudaString != nullptr) && (PyUnicode_Check(cudaString) != 0))
	{
		// get the cuda source code
		std::string cudasource = CUDAKernelWriter::TO_STRING(cudaString);

		std::map<std::string, std::string> headers = GetHybPythonHeaders();

		if (PyDict_SetItemString(dict, "boundscheck", boundscheck ? Py_True : Py_False) != 0)
			return nullptr;

		// compile it
		std::pair < std::string, std::string> ptxlog = GeneratePTX(cudasource, headers,
			KernelDefines(kernel));

		if (!SetDictString(dict, "ptx", ptxlog.first) ||
			!SetDictString(dict, "nvrtclog", ptxlog.second))
			return nullptr;

		if (ptxlog.first.size() == 0)
		{
			std::string report("ERROR in cuda JIT :\n");
			report.append(ptxlog.second);

			PyErr_SetString(PyExc_RuntimeError, report.c_str());
			return nullptr;
		}

		// since we reuse kernel, increase ref
		Py_XINCREF(kernel);
		return kernel;
	}
	else
	{
		PyErr_SetString(PyExc_RuntimeError, "could not find cuda source code in result");
		return nullptr;
	}
	}
	HYB_CATCH_ALL("cudajitcode")
}

#include "nvrtc.h" // runtime compilation of C++
#include <cuda.h> // cuda driver 

/*

import inspect
import hybridcuda
import hello_cudapython
cures = hybridcuda.initcuda()
hc = hybridcuda.processfunction(hello_cudapython.kernel)
hc = hybridcuda.cudajitcode(hc)
hc = hybridcuda.ptxlinkcode(hc)

*/
static PyObject* hybridcuda_ptxlinkcode(PyObject* self, PyObject* args)
{
	PyObject* dict;
	if (!PyArg_ParseTuple(args, "O", &dict))
		return NULL;

	PyObject* kernel = dict;

	// Same checks as cudajitcode, for the same reason: ptxlinkcode on a kernel
	// that had not been through cudajitcode segfaulted on the missing key.
	if (!PyDict_Check(kernel))
	{
		PyErr_SetString(PyExc_TypeError, "ptxlinkcode: expected the dict cudajitcode returns");
		return nullptr;
	}

	try
	{
	// ptx source code is in dict["ptx"]
	PyObject* ptxString = PyDict_GetItemString(kernel, "ptx");

	if ((ptxString != nullptr) && (PyUnicode_Check(ptxString) != 0))
	{
		// get the ptx source code
		std::string ptxsource = CUDAKernelWriter::TO_STRING(ptxString);

		std::string image;
		std::pair<std::string,std::string> log = GenerateModule(ptxsource, &image);

		if (image.empty())
		{
			std::string report("ERROR in module generation :\n");
			report.append(log.second);

			PyErr_SetString(PyExc_RuntimeError, report.c_str());
			return nullptr;
		}

		// bytes, which own their memory. This was a memoryview over the
		// linker's buffer, kept alive by never destroying the linker.
		PyObject* cubin = PyBytes_FromStringAndSize(image.data(), (Py_ssize_t)image.size());
		if (cubin == nullptr)
			return nullptr;
		const int stored = PyDict_SetItemString(dict, "cubin", cubin);
		Py_DECREF(cubin);
		if ((stored != 0) || !SetDictString(dict, "linkerinfo", log.first))
			return nullptr;

		// since we reuse kernel, increase ref
		Py_XINCREF(kernel);
		return kernel;
	}
	else
	{
		PyErr_SetString(PyExc_RuntimeError,
			"ptxlinkcode: no PTX in this kernel -- call cudajitcode on it first");
		return nullptr;
	}
	}
	HYB_CATCH_ALL("ptxlinkcode")
}

// A kernel's module, kept loaded between launches.
//
// launch used to load the module and -- once it stopped leaking it -- unload
// it again on every call: 1.9 ms for a launch with no array at all, most of
// it the driver building and tearing down the same module. It lives in the
// kernel dict now, in a capsule whose destructor unloads it, so the kernel
// owns it and it goes when the kernel goes.
//
// A module belongs to the context it was loaded in. Three things say whether
// a cached one may still be used:
//  - the generation, which initcuda advances: a second initcuda pushes a new
//    context and everything loaded before it belongs to the one underneath;
//  - the context itself, compared with the current one, which is what makes
//    a launch from another thread reload rather than use a foreign handle;
//  - what it was loaded from: the image object by identity, held so that its
//    address cannot be reused, or -- for a kernel given lambdas, which is
//    compiled at launch -- the source it was compiled from.
static unsigned long long sg_contextGeneration = 0;

static const char* const CACHED_MODULE_CAPSULE = "hybridcuda.module";

struct CachedModule
{
	CUmodule handle;
	CUcontext context;
	unsigned long long generation;
	PyObject* image;      // strong reference, or null on the lambda path
	std::string source;   // empty unless compiled at launch
};

static bool CachedModuleIsLive(const CachedModule* cached)
{
	CUcontext current = nullptr;
	return (cached->generation == sg_contextGeneration) &&
		(::cuCtxGetCurrent(&current) == CUDA_SUCCESS) &&
		(current != nullptr) && (current == cached->context);
}

static void DestroyCachedModule(PyObject* capsule)
{
	CachedModule* cached = (CachedModule*)PyCapsule_GetPointer(capsule, CACHED_MODULE_CAPSULE);
	if (cached == nullptr)
	{
		PyErr_Clear();
		return;
	}
	// Only in its own context. Anywhere else the handle means nothing to the
	// driver, and the module goes with its context when that is destroyed.
	if ((cached->handle != nullptr) && CachedModuleIsLive(cached))
		::cuModuleUnload(cached->handle);
	Py_XDECREF(cached->image);
	delete cached;
}

// The module cached under `key` if it is still the right one, or null -- in
// which case a stale entry has been dropped, and unloaded if it could be.
static CUmodule FindCachedModule(PyObject* kernel, const char* key, PyObject* image,
	const std::string& source)
{
	PyObject* capsule = PyDict_GetItemString(kernel, key);
	if (capsule == nullptr)
		return nullptr;
	if (PyCapsule_IsValid(capsule, CACHED_MODULE_CAPSULE))
	{
		const CachedModule* cached =
			(const CachedModule*)PyCapsule_GetPointer(capsule, CACHED_MODULE_CAPSULE);
		if ((cached != nullptr) && CachedModuleIsLive(cached) &&
			(cached->image == image) && (cached->source == source))
			return cached->handle;
	}
	PyErr_Clear();
	if (PyDict_DelItemString(kernel, key) != 0)
		PyErr_Clear();
	return nullptr;
}

// Hands `handle` to the kernel dict. On failure it has been unloaded and a
// Python error is set.
static bool StoreCachedModule(PyObject* kernel, const char* key, CUmodule handle,
	PyObject* image, const std::string& source)
{
	CachedModule* cached = new CachedModule();
	cached->handle = handle;
	cached->context = nullptr;
	::cuCtxGetCurrent(&(cached->context));
	cached->generation = sg_contextGeneration;
	cached->image = image;
	Py_XINCREF(image);
	cached->source = source;

	PyObject* capsule = PyCapsule_New(cached, CACHED_MODULE_CAPSULE, DestroyCachedModule);
	if (capsule == nullptr)
	{
		::cuModuleUnload(handle);
		Py_XDECREF(image);
		delete cached;
		return false;
	}
	// The dict holds the only reference from here on; if it would not take
	// it, dropping ours runs the destructor, which unloads.
	const int rc = PyDict_SetItemString(kernel, key, capsule);
	Py_DECREF(capsule);
	return rc == 0;
}

static PyObject* hybridcuda_initcuda(PyObject* self, PyObject* args)
{
	CUresult cures = ::cuInit(0);
	CUdevice dev;
	CUcontext ctx;

	// create context
	if (cures == CUDA_SUCCESS)
		// at the moment, only use device zero	
		cures = ::cuDeviceGet(&dev, 0);
	if (cures == CUDA_SUCCESS)
	{
		// CUDA 13 renamed cuCtxCreate's implementation to _v4 and gave it a
		// fourth parameter, a CUctxCreateParams* for green contexts. Nothing
		// Windows-specific: a CUDA 13 toolkit on Linux fails to compile here
		// just the same, which is why this is version-gated and not
		// platform-gated.
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13000)
		cures = ::cuCtxCreate(&ctx, NULL,
			CU_CTX_MAP_HOST | CU_CTX_SCHED_BLOCKING_SYNC, dev);
#else
		cures = ::cuCtxCreate(&ctx, CU_CTX_MAP_HOST | CU_CTX_SCHED_BLOCKING_SYNC, dev);
#endif
	}
	// Every module loaded so far belongs to the context this one now sits on
	// top of; see CachedModule.
	if (cures == CUDA_SUCCESS)
		++sg_contextGeneration;
	return PyLong_FromLong(cures);
}

#include "Runtime/Marshaller.h"
/*

import inspect
import hybridcuda
import hello_cudapython
cures = hybridcuda.initcuda()
hc = hybridcuda.processfunction(hello_cudapython.kernel)
hc = hybridcuda.cudajitcode(hc)
hc = hybridcuda.ptxlinkcode(hc)

import numpy as np
a = np.ones(10)
b = np.ones(10)
c = np.zeros(10)
hc = hybridcuda.launch(hc, 1,1,1, 1,1,1, 0,0,  10, a,b,c)

*/
// The Python exception a kernel raised, from the code the device left behind.
//
// The type is looked up among the builtins, which is where every exception a
// kernel can name without an import lives. Anything else -- a class of the
// user's own -- is raised as RuntimeError with its name in the message, since
// the launcher has no module to find it in.
static PyObject* SetKernelRaised(PyObject* kernel, int code)
{
	// Negative codes are the runtime's own, see py_index_in in hybpython.cuh:
	// -(axis + 1) for an array, -64 for a list or a tuple, and -65 for an
	// array that is not what its annotation says, see np_typed_is. The runtime
	// knows which axis and not which line, so the kernel is all that can be
	// named.
	if (code < 0)
	{
		PyObject* name = PyDict_GetItemString(kernel, "kernelname");
		const char* where = ((name != nullptr) && PyUnicode_Check(name)) ? PyUnicode_AsUTF8(name) : nullptr;
		if (where == nullptr)
		{
			PyErr_Clear();
			where = "?";
		}
		if (code == -65)
			PyErr_Format(PyExc_TypeError,
				"an array is not of the dtype and rank its NDArray annotation and its "
				"subscripts say (raised on the device in kernel %s)", where);
		else if (code == -64)
			PyErr_Format(PyExc_IndexError,
				"list index out of range (raised on the device in kernel %s)", where);
		else
			PyErr_Format(PyExc_IndexError,
				"index out of bounds on axis %d of an array (raised on the device in kernel %s)",
				-code - 1, where);
		return nullptr;
	}

	PyObject* raises = PyDict_GetItemString(kernel, "raises");
	const char* type = nullptr;
	const char* message = nullptr;
	const char* function = nullptr;
	const char* file = nullptr;
	int line = 0;
	if ((raises == nullptr) || !PyList_Check(raises) || (code < 1) ||
		(code > PyList_GET_SIZE(raises)) ||
		!PyTuple_Check(PyList_GET_ITEM(raises, code - 1)) ||
		!PyArg_ParseTuple(PyList_GET_ITEM(raises, code - 1), "ssssi",
			&type, &message, &function, &file, &line))
	{
		PyErr_Clear();
		PyErr_Format(PyExc_RuntimeError,
			"launch: the kernel raised an exception it has no record of (code %d)", code);
		return nullptr;
	}

	PyObject* builtins = PyEval_GetBuiltins();
	PyObject* cls = (builtins != nullptr) ? PyDict_GetItemString(builtins, type) : nullptr;
	const bool known = (cls != nullptr) && PyExceptionClass_Check(cls);

	std::string text;
	if (!known)
	{
		text += type;
		text += ": ";
	}
	text += message;
	if (message[0] != 0)
		text += " (";
	text += "raised on the device in ";
	text += function;
	text += ", ";
	text += file;
	text += " line ";
	text += std::to_string(line);
	if (message[0] != 0)
		text += ")";

	PyErr_SetString(known ? cls : PyExc_RuntimeError, text.c_str());
	return nullptr;
}

// One of launch's eight integers, by name. PyNumber_Index so that a numpy
// integer is accepted like a Python one, and checked because the unchecked
// PyLong_AsLong this replaces turned "a" into -1 with an exception left
// pending.
static bool LaunchInteger(PyObject* args, Py_ssize_t index, const char* name,
	long long lo, long long hi, long long* out)
{
	PyObject* asindex = PyNumber_Index(PyTuple_GET_ITEM(args, index));
	if (asindex == nullptr)
	{
		PyErr_Clear();
		PyErr_Format(PyExc_TypeError, "launch: %s must be an integer, not %.100s",
			name, Py_TYPE(PyTuple_GET_ITEM(args, index))->tp_name);
		return false;
	}
	int overflow = 0;
	const long long value = PyLong_AsLongLongAndOverflow(asindex, &overflow);
	Py_DECREF(asindex);
	if ((overflow != 0) || (value < lo) || (value > hi))
	{
		PyErr_Format(PyExc_ValueError, "launch: %s is out of range", name);
		return false;
	}
	*out = value;
	return true;
}

static PyObject* hybridcuda_launch(PyObject* self, PyObject* args, PyObject* kwargs)
{
	// Nothing here was checked: a missing argument, a first argument that was
	// not a kernel, a kernel that had not been linked -- each read through a
	// null pointer and ended the interpreter with a segfault.
	static const Py_ssize_t FIXED = 9;
	// One slot per parameter. This was a 2048-byte buffer the parameters were
	// packed into with nothing counting them.
	static const Py_ssize_t MAX_PARAMS = 256;

	const Py_ssize_t nargs = PyTuple_GET_SIZE(args);
	if (nargs < FIXED)
	{
		PyErr_Format(PyExc_TypeError,
			"launch(hc, gridx, gridy, gridz, blockx, blocky, blockz, shared, stream, "
			"*kernelargs) takes at least %zd arguments, %zd given", FIXED, nargs);
		return nullptr;
	}

	// The kernel's own arguments are positional, so a keyword is launch's.
	// There is one: arrays="map", the default, or arrays="copy". See
	// Marshaller::copyarrays for what the choice is between.
	bool copyarrays = false;
	if (kwargs != nullptr)
	{
		PyObject* key;
		PyObject* value;
		Py_ssize_t pos = 0;
		while (PyDict_Next(kwargs, &pos, &key, &value))
		{
			if (PyUnicode_CompareWithASCIIString(key, "arrays") != 0)
			{
				PyErr_Format(PyExc_TypeError,
					"launch: unexpected keyword argument '%U'; the kernel's arguments are "
					"positional, and launch itself takes only arrays=", key);
				return nullptr;
			}
			const bool map = PyUnicode_Check(value) &&
				(PyUnicode_CompareWithASCIIString(value, "map") == 0);
			const bool copy = PyUnicode_Check(value) &&
				(PyUnicode_CompareWithASCIIString(value, "copy") == 0);
			if (!map && !copy)
			{
				PyErr_Format(PyExc_ValueError,
					"launch: arrays must be \"map\" or \"copy\", not %R", value);
				return nullptr;
			}
			copyarrays = copy;
		}
	}

	PyObject* kernel = PyTuple_GET_ITEM(args, 0);
	PyObject* arglist = PyDict_Check(kernel) ? PyDict_GetItemString(kernel, "argtypes") : nullptr;
	PyObject* kernelnameobject = PyDict_Check(kernel) ? PyDict_GetItemString(kernel, "kernelname") : nullptr;
	if ((arglist == nullptr) || !PyList_Check(arglist) ||
		(kernelnameobject == nullptr) || !PyUnicode_Check(kernelnameobject))
	{
		PyErr_SetString(PyExc_TypeError,
			"launch: the first argument must be a kernel, the dict processfunction returns");
		return nullptr;
	}

	static const char* const names[8] = { "gridx", "gridy", "gridz",
		"blockx", "blocky", "blockz", "shared", "stream" };
	long long fixed[8];
	for (int k = 0; k < 8; ++k)
	{
		// The stream is a handle, so any 64 bits; the rest are counts.
		const bool handle = (k == 7);
		if (!LaunchInteger(args, k + 1, names[k], handle ? LLONG_MIN : 0,
			handle ? LLONG_MAX : INT_MAX, &fixed[k]))
			return nullptr;
	}
	const CUstream stream = (CUstream)fixed[7];

	const Py_ssize_t nparams = PyList_GET_SIZE(arglist);
	const Py_ssize_t firstParamArgID = FIXED;
	if ((nargs - FIXED) != nparams)
	{
		// Too few read past the end of the tuple; too many were dropped
		// without a word.
		PyErr_Format(PyExc_TypeError, "launch: kernel '%U' takes %zd argument(s), %zd given",
			kernelnameobject, nparams, nargs - FIXED);
		return nullptr;
	}
	if (nparams > MAX_PARAMS)
	{
		PyErr_Format(PyExc_ValueError, "launch: a kernel can take at most %zd arguments", MAX_PARAMS);
		return nullptr;
	}

	// Owned by the kernel dict, not by this call: see CachedModule. It was
	// loaded on each launch and never unloaded, which is ten megabytes of
	// device memory per thousand launches, and rather more on the host.
	CUmodule hmodule = nullptr;

	CUfunction hKernel;
	CUresult cures;

	try
	{
	// prepare parameters. Whatever it still holds on an early return is
	// released when this block is left.
	Marshaller marshaller;
	marshaller.copyarrays = copyarrays;

	std::vector<thing> kernelparams((size_t)(nparams > 0 ? nparams : 1));
	std::vector<void*> kpaddr((size_t)(nparams > 0 ? nparams : 1), nullptr);

	for (Py_ssize_t k = 0; k < nparams; ++k)
	{
		try
		{
			PyObject* arg = PyTuple_GET_ITEM(args, firstParamArgID + k);
			std::string expectedType = CUDAKernelWriter::TO_STRING(PyList_GET_ITEM(arglist, k));
			kpaddr[(size_t)k] = &kernelparams[(size_t)k];
			marshaller.MarshalForType(expectedType, arg, (char*)&kernelparams[(size_t)k]);
		}
		catch (HybridPythonResult er)
		{
			PyErr_Clear();
			char buffer[1024];
			::snprintf(buffer, 1024, "Error marshalling parameter %d of the kernel : %d",
				(int)k + 1, (int)er);
			SetHybridErrorRaw(buffer);
			return nullptr;
		}
		HYB_CATCH_ALL("launch (marshalling)")
	}

	// arrays="copy": every array is known now, so the copies can be made.
	try
	{
		marshaller.FinishCopies();
	}
	HYB_CATCH_ALL("launch (copying arrays to the device)")

	// check if supplemental code is needed
	if (marshaller.functioncudacode.size() != 0)
	{
		// here, we get the cuda code (may think things otherwise with libraries...
		PyObject* kernelcuda = PyDict_GetItemString(kernel, "cuda");
		if ((kernelcuda == nullptr) || !PyUnicode_Check(kernelcuda))
		{
			PyErr_SetString(PyExc_RuntimeError, "launch: the kernel has no CUDA source to compile its lambdas with");
			return nullptr;
		}
		std::string kernelsourcestring = CUDAKernelWriter::TO_STRING(kernelcuda);

		std::map<std::string, std::string> headers = GetHybPythonHeaders();

		std::string cudasource;

		cudasource.append(kernelsourcestring);
		for (auto iter = marshaller.functioncudacode.begin(); iter != marshaller.functioncudacode.end(); ++iter)
		{
			cudasource.append(iter->second);
		}

		// The same kernel with the same lambdas is the same source, and
		// compiling and linking it again on every launch was the larger
		// part of what such a launch cost.
		hmodule = FindCachedModule(kernel, "_lambdamodule", nullptr, cudasource);
		if (hmodule == nullptr)
		{
			// compile it
			std::pair < std::string, std::string> ptxlog = GeneratePTX(cudasource, headers,
				KernelDefines(kernel));
			std::string ptxsource = ptxlog.first;
			if (ptxsource.size() == 0)
			{
				std::string report("ERROR in JITing code with lambdas :\n");
				report.append(ptxlog.second);
				PyErr_SetString(PyExc_RuntimeError, report.c_str());
				return nullptr;
			}

			// link it
			std::string image;
			std::pair<std::string, std::string> log = GenerateModule(ptxsource, &image);
			if (image.empty())
			{
				std::string report("ERROR in module generation :\n");
				report.append(log.second);

				PyErr_SetString(PyExc_RuntimeError, report.c_str());
				return nullptr;
			}

			// we have our cubin =>  load it
			cures = cuModuleLoadData(&hmodule, image.data());
			if (cures != CUDA_SUCCESS)
				return SetCudaError("launch: loading the module failed", cures);
			if (!StoreCachedModule(kernel, "_lambdamodule", hmodule, nullptr, cudasource))
				return nullptr;
		}
	} else {
		// Any object with a buffer: bytes, which is what ptxlinkcode stores,
		// or the memoryview it used to.
		PyObject* kernelimage = PyDict_GetItemString(kernel, "cubin");
		if (kernelimage != nullptr)
			hmodule = FindCachedModule(kernel, "_module", kernelimage, std::string());
		if (hmodule == nullptr)
		{
			Py_buffer image;
			if ((kernelimage == nullptr) || (PyObject_GetBuffer(kernelimage, &image, PyBUF_SIMPLE) != 0))
			{
				PyErr_Clear();
				PyErr_Format(PyExc_RuntimeError,
					"launch: kernel '%U' has not been linked -- call cudajitcode and ptxlinkcode on it first",
					kernelnameobject);
				return nullptr;
			}
			// The driver copies the image, so the buffer is not needed past this.
			cures = cuModuleLoadData(&hmodule, image.buf);
			PyBuffer_Release(&image);
			if (cures != CUDA_SUCCESS)
				return SetCudaError("launch: loading the module failed", cures);
			if (!StoreCachedModule(kernel, "_module", hmodule, kernelimage, std::string()))
				return nullptr;
		}
	}

	{
		std::string kernelname = CUDAKernelWriter::TO_STRING(kernelnameobject);

		cures = cuModuleGetFunction(&hKernel, hmodule, kernelname.c_str());
		if (cures != CUDA_SUCCESS)
			return SetCudaError("launch: the kernel is not in its module", cures);
	}

	// solve device link table -> a.k.a. .reloc ?
	for (auto iter = marshaller.devicelinktable.begin(); iter != marshaller.devicelinktable.end(); ++iter)
	{
		// get device pointer
		CUdeviceptr funcptrdev;
		size_t ptrsize;
		cures = cuModuleGetGlobal(&funcptrdev, &ptrsize, hmodule, iter->first.c_str());
		if (cures != CUDA_SUCCESS)
			return SetCudaError("launch: cannot find the symbol of a function argument", cures);
		if (ptrsize != sizeof(void*))
		{
			PyErr_SetString(PyExc_RuntimeError, "CANNOT RECOVER MARSHALLED FUNCTION POINTER");
			return nullptr;
		}
		// this is the pointer to d_func, we want to read from it
		void* funcptr;
		cures = cuMemcpyDtoH(&funcptr, funcptrdev, ptrsize);
		if (cures != CUDA_SUCCESS)
			return SetCudaError("launch: cannot read a function argument's pointer", cures);

		for (size_t k = 0; k < iter->second.size(); ++k)
		{
			*(iter->second[k]) = funcptr;
		}
	}

	// call kernel
	cures = cuLaunchKernel(hKernel, (unsigned int)fixed[0], (unsigned int)fixed[1], (unsigned int)fixed[2],
		(unsigned int)fixed[3], (unsigned int)fixed[4], (unsigned int)fixed[5],
		(unsigned int)fixed[6], stream, &kpaddr[0], nullptr);
	if (cures != CUDA_SUCCESS)
		return SetCudaError("launch: cuLaunchKernel refused the launch", cures,
			(cures == CUDA_ERROR_INVALID_VALUE)
				? "check the grid and block dimensions against the device's limits" : nullptr);
	cures = ::cuCtxSynchronize();
	if (cures != CUDA_SUCCESS)
		return SetCudaError("launch: the kernel failed", cures,
			((cures == CUDA_ERROR_LAUNCH_FAILED) || (cures == CUDA_ERROR_ILLEGAL_INSTRUCTION) ||
			 (cures == CUDA_ERROR_ILLEGAL_ADDRESS) || (cures == CUDA_ERROR_HARDWARE_STACK_ERROR))
				? "a thread trapped -- an index outside its array, or a value of the wrong type. "
				  "The CUDA context does not survive this: restart the process"
				: nullptr);

	// Did a thread raise? Asked of a kernel that has a raise or an assert in
	// it, and of one compiled with the bounds check -- an index can be wrong
	// in any kernel, so that is every kernel unless cudajitcode was told no.
	// Only a kernel with neither pays nothing. The cell is cleared once
	// read, because the module stays loaded and the next launch starts from
	// it.
	int raised = 0;
	{
		PyObject* raises = PyDict_GetItemString(kernel, "raises");
		const bool hasraise = (raises != nullptr) && PyList_Check(raises) &&
			(PyList_GET_SIZE(raises) > 0);
		if (hasraise || KernelChecksBounds(kernel))
		{
			CUdeviceptr cell = 0;
			size_t cellsize = 0;
			if ((cuModuleGetGlobal(&cell, &cellsize, hmodule, "hybpython_raised") == CUDA_SUCCESS) &&
				(cellsize == sizeof(int)))
			{
				if (cuMemcpyDtoH(&raised, cell, sizeof(int)) != CUDA_SUCCESS)
					raised = 0;
				else if (raised != 0)
				{
					const int none = 0;
					cuMemcpyHtoD(cell, &none, sizeof(int));
				}
			}
		}
	}

	// arrays="copy": what the kernel wrote comes home, raised or not -- the
	// same partial results a mapped array would be holding.
	try
	{
		marshaller.CopyBack();
	}
	HYB_CATCH_ALL("launch (copying arrays back)")

	// unmap ! Before the exception is raised: the arrays have to be released
	// and the lists read back whether or not the kernel ran to the end.
	for (Py_ssize_t k = 0; k < nparams; ++k)
	{
		try
		{
			PyObject* arg = PyTuple_GET_ITEM(args, firstParamArgID + k);
			marshaller.UnMarshal(arg);
		}
		catch (HybridPythonResult er)
		{
			char buffer[1024];
			::snprintf(buffer, 1024, "Error unmarshalling parameter : %d", er);
			SetHybridErrorRaw(buffer);
			return nullptr;
		}
		HYB_CATCH_ALL("launch (unmarshalling)")
	}

	if (raised != 0)
		return SetKernelRaised(kernel, raised);
	}
	HYB_CATCH_ALL("launch")

	// since we reuse kernel, increase ref
	Py_XINCREF(kernel);
	return kernel;
}

/*

import hybridcuda
import numpy as np
a = np.zeros(5)
hybridcuda.inspect(a)

*/
static PyObject* hybridcuda_inspect(PyObject* self, PyObject* args)
{
	PyObject* param;
	if (!PyArg_ParseTuple(args, "O", &param))
		return NULL;

	return PyLong_FromLong(42);
}

static PyMethodDef HybridCUDAMethods[] = {
	// ...
	{"version",  hybridcuda_version, METH_VARARGS, "Return version."},
	{"processfunction", (PyCFunction)(void(*)(void))hybridcuda_processfunction, METH_VARARGS | METH_KEYWORDS,
		"processfunction(function, target=\"cuda\"): transcode a Python function to a kernel."},
	{"processlambda", (PyCFunction)(void(*)(void))hybridcuda_processlambda, METH_VARARGS | METH_KEYWORDS,
		"processlambda(function, target=\"cuda\"): transcode a lambda to a device function."},
	{"processfunctionsource",  hybridcuda_processfunctionsource, METH_VARARGS, "Process a function source code."},
	{"initcuda", hybridcuda_initcuda, METH_VARARGS, "Initialize CUDA context." },
	{"cudajitcode", hybridcuda_cudajitcode, METH_VARARGS, "JIT cuda source code." },
	{"ptxlinkcode", hybridcuda_ptxlinkcode, METH_VARARGS, "Link ptx code to a module code." },
	{"launch", (PyCFunction)(void(*)(void))hybridcuda_launch, METH_VARARGS | METH_KEYWORDS,
		"Launch kernel. \n"
		"usage: \n"
		"    launch (hc\n"
		"			,gridDimX,gridDimY,gridDimZ\n"
		"			,blockDimX,blockDimY,blockDimZ\n"
		"			,shared,stream,\n"
		"			,*{kernelfunctionarguments}\n"
		"			,arrays=\"map\")\n"
		"where: \n"
		"	gridDimX,gridDimY,gridDimZ define grid configuration \n"
		"	blockDimX,blockDimY,blockDimZ define block configuration \n"
		"	shared,stream define shared memory amount (in bytes) and cuda stream \n"
		"	*{kernelfunctionarguments} stands for all arguments in function call \n"
		"	arrays is \"map\" to page-lock numpy arrays and map them to the device, \n"
		"	or \"copy\" to copy them there and back; a read-only array is not copied back"
		""},
	{"disassemble", hybridcuda_disassemble, METH_VARARGS, "INTERNAL USE ONLY." },
	{"inspect", hybridcuda_inspect, METH_VARARGS, "INTERNAL USE ONLY." },

	 // ...
    {NULL, NULL, 0, NULL}        /* Sentinel */
};

// The binary sits inside the hybridcuda package, so it is _hybridcuda and
// CPython looks for PyInit__hybridcuda -- the last dotted component, with the
// package's own name nowhere in it. The package exists because the CUDA DLLs
// have to be findable before this is loaded, which only Python code running
// first can arrange; see hybridcuda/__init__.py.
static struct PyModuleDef hybridcudamodule = {
	PyModuleDef_HEAD_INIT,
	"hybridcuda._hybridcuda",   /* name of module */
	NULL, // spam_doc, /* module documentation, may be NULL */
	-1,       /* size of per-interpreter state of the module,
				 or -1 if the module keeps state in global variables. */
	HybridCUDAMethods
};

PyMODINIT_FUNC
PyInit__hybridcuda(void)
{
	PyObject *m;

	m = PyModule_Create(&hybridcudamodule);
	if (m == NULL)
		return NULL;

	// Left as hybridcuda.error: it is the name a user sees in a traceback, and
	// the package re-exports it as hybridcuda.error.
	HybridCUDAError = PyErr_NewException("hybridcuda.error", NULL, NULL);
	Py_INCREF(HybridCUDAError);
	PyModule_AddObject(m, "error", HybridCUDAError);
	return m;
}

#endif