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

// Whether `item` is an instance of the type with this tp_name, or of a type
// derived from it.
//
// The marshaller told types apart by comparing the object's own tp_name, so a
// subclass was nothing it recognised: a numpy.memmap, or any ndarray view
// under another class, was refused as "Error marshalling parameter". The MRO
// is walked instead of importing numpy's C API, which this extension does not
// otherwise need.
static bool IsInstanceNamed(PyObject* item, const char* tpname)
{
	PyTypeObject* type = Py_TYPE(item);
	if (::strcmp(type->tp_name, tpname) == 0)
		return true;
	PyObject* mro = type->tp_mro;
	if ((mro == nullptr) || !PyTuple_Check(mro))
		return false;
	for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(mro); ++k)
	{
		PyObject* base = PyTuple_GET_ITEM(mro, k);
		if (PyType_Check(base) && (::strcmp(((PyTypeObject*)base)->tp_name, tpname) == 0))
			return true;
	}
	return false;
}

// The Python value of a numpy scalar or a zero-axis array, as a new
// reference, or null for anything else.
//
// numpy.int64(64) is not a Python int and numpy.float32(1.5) is not a Python
// float, so `launch(hc, ..., a.sum(), a)` and `numpy.int32(n)` were refused,
// where the same numbers written as literals were taken. `.item()` is numpy's
// own conversion and answers int, float, bool or complex.
//
// The builtin types are turned away first, so the common case costs no
// attribute lookup.
static PyObject* UnboxNumpyScalar(PyObject* item)
{
	PyTypeObject* type = Py_TYPE(item);
	if ((type == &PyLong_Type) || (type == &PyFloat_Type) || (type == &PyBool_Type) ||
		(type == &PyComplex_Type) || (type == &PyList_Type) || (type == &PyTuple_Type) ||
		(type == &PyFunction_Type) || (type == &PyCell_Type))
		return nullptr;
	if (!IsInstanceNamed(item, "numpy.generic") && !IsInstanceNamed(item, "numpy.ndarray"))
		return nullptr;

	PyObject* nd = PyObject_GetAttrString(item, "ndim");
	const bool scalar = (nd != nullptr) && PyLong_Check(nd) && (PyLong_AsLong(nd) == 0);
	Py_XDECREF(nd);
	if (!scalar)
	{
		PyErr_Clear();
		return nullptr;
	}
	PyObject* value = PyObject_CallMethod(item, "item", nullptr);
	if (value == nullptr)
		PyErr_Clear();
	return value;
}

struct Marshaller
{

	// TODO : merge with hybpython.cuh => single source code !!!
	// Mirrors hybpython::npshape. numpyndarray<dim> is a double* followed by
	// dim of these, and dim is only known at run time here, so the struct that
	// goes to the device is assembled as bytes rather than declared.
	struct npshape
	{
		int64_t stride; // in bytes
		int64_t shape;
	};

	static_assert(sizeof(npshape) == 16, "INCONSISTENT SIZEOF npshape");

	// numpyndarray<dim> declares shape[dim]; nothing in the runtime limits dim,
	// but a kernel wanting more axes than this is not what this path is for.
	static const int MAX_NUMPY_DIM = 4;

	// Mirrors hybpython::npdtype. float64 is 0 there as well, so a tag with
	// nothing in its dtype bits still means float64.
	enum npdtype
	{
		np_float64 = 0,
		np_float32,
		np_int64,
		np_int32,
		np_int16,
		np_int8,
		np_uint64,
		np_uint32,
		np_uint16,
		np_uint8,
		np_bool,
	};

	// The buffer protocol's format code for each dtype a kernel can hold, with
	// the size the device side will read. A code does not determine a width:
	// numpy spells int64 'l' where long is 64 bits and int32 'l' where it is
	// 32, so the same code appears twice with different widths and the lookup
	// matches on both. Windows is the second case -- LLP64 -- and read as
	// eight bytes its int32 arrays came back as "a dtype no kernel can hold".
	//
	// Absent on purpose: 'e' (float16) needs __half on the device, 'Zd'
	// (complex128) is two cells per element with a conversion of its own, and
	// the object and string dtypes are not data a kernel can hold. Each is
	// refused by name below.
	struct npformat
	{
		const char* format;
		npdtype dtype;
		size_t itemsize;
	};

	static const npformat* NumpyFormats(int* count)
	{
		static const npformat formats[] = {
			{ "d", np_float64, 8 },
			{ "f", np_float32, 4 },
			{ "q", np_int64,   8 },
			{ "l", np_int64,   8 },   // LP64: Linux, macOS
			{ "l", np_int32,   4 },   // LLP64: Windows
			{ "i", np_int32,   4 },
			{ "h", np_int16,   2 },
			{ "b", np_int8,    1 },
			{ "Q", np_uint64,  8 },
			{ "L", np_uint64,  8 },   // LP64
			{ "L", np_uint32,  4 },   // LLP64
			{ "I", np_uint32,  4 },
			{ "H", np_uint16,  2 },
			{ "B", np_uint8,   1 },
			{ "?", np_bool,    1 },
		};
		*count = (int)(sizeof(formats) / sizeof(formats[0]));
		return formats;
	}

	// What a parameter annotated NDArray[...] is declared as, for each dtype:
	// the cell type in hybpython::nparray<...>, which is how "argtypes" spells
	// it, and numpy's name, which is how a message has to.
	struct nptyped
	{
		const char* celltype;
		npdtype dtype;
		const char* numpyname;
	};

	static const nptyped* TypedArrayOf(int dtype, const std::string* celltype)
	{
		static const nptyped typed[] = {
			{ "double",   np_float64, "float64" },
			{ "float",    np_float32, "float32" },
			{ "int64_t",  np_int64,   "int64" },
			{ "int32_t",  np_int32,   "int32" },
			{ "int16_t",  np_int16,   "int16" },
			{ "int8_t",   np_int8,    "int8" },
			{ "uint64_t", np_uint64,  "uint64" },
			{ "uint32_t", np_uint32,  "uint32" },
			{ "uint16_t", np_uint16,  "uint16" },
			{ "uint8_t",  np_uint8,   "uint8" },
			{ "bool",     np_bool,    "bool_" },
		};
		for (size_t k = 0; k < sizeof(typed) / sizeof(typed[0]); ++k)
			if ((celltype != nullptr) ? (*celltype == typed[k].celltype)
				: (dtype == (int)(typed[k].dtype)))
				return &typed[k];
		return nullptr;
	}

	struct pylist
	{
		int64_t _size;
		thing* data;
	};

	static_assert(sizeof(pylist) == 16, "INCONSISTENT SIZEOF pylist");

	std::map<PyObject*, CUdeviceptr> ghosts;
	std::map<PyObject*, std::vector <void*>> mappeddata;
	std::map<PyObject*, std::vector<void*>> hostgarbage;
	std::map<PyObject*, std::vector<CUdeviceptr>> devicegarbage;

	// at key address, the pointer to the method named by value should be set.
	// for each method symbol, 
	std::map<std::string, std::vector<void**>> devicelinktable;
	std::map<PyObject*, std::string> functioncudacode;

	// launch(..., arrays="copy"): an array's memory is copied to the device
	// and back instead of being page-locked and mapped.
	//
	// Mapped memory is read across the bus. A kernel that passes over its
	// arrays once, or that stays near where it last read, does not notice --
	// mapping costs it less than two copies would. One that comes back to the
	// same cells from far away, or reads at random, pays for every read: an
	// untiled 2000x2000 matrix product measured 13 times slower mapped than
	// copied, copies included, and random gathers 7 times.
	//
	// The copies are made once every argument is known, not as each array is
	// met, because two arguments can be views of the same memory -- a[::2]
	// and a[1::2], two columns of a matrix. Copied one by one they would be
	// two device buffers, each coming back over the other's results. So the
	// host ranges are merged first and each merged range is one buffer:
	// views that share memory on the host share it on the device, as they do
	// when mapped.
	bool copyarrays = false;

	struct PendingCopy
	{
		CUdeviceptr descriptor;   // where the device-side data pointer goes
		char* low;                // the host range the array occupies
		size_t span;
		int64_t minoff;           // buf - low is -minoff, see MapNumpyArray
		bool readonly;
	};
	std::vector<PendingCopy> pendingcopies;

	struct CopiedRegion
	{
		char* low;
		size_t span;
		CUdeviceptr device;
		bool writeback;
	};
	std::vector<CopiedRegion> copiedregions;

	// Whatever a launch that did not get as far as UnMarshal left behind: a
	// marshalling error half way through the arguments, a module that would
	// not load, a kernel that failed. All of those returned with the arrays
	// still page-locked and the device blocks still allocated. A closure's
	// captures land here too, on every launch -- nothing ever unmarshalled
	// them. After a clean launch the three maps are already empty.
	~Marshaller()
	{
		for (auto iter = mappeddata.begin(); iter != mappeddata.end(); ++iter)
			for (size_t k = 0; k < iter->second.size(); ++k)
				UnMapData(iter->second[k]);
		for (auto iter = hostgarbage.begin(); iter != hostgarbage.end(); ++iter)
			for (size_t k = 0; k < iter->second.size(); ++k)
				::free(iter->second[k]);
		for (auto iter = devicegarbage.begin(); iter != devicegarbage.end(); ++iter)
			for (size_t k = 0; k < iter->second.size(); ++k)
				::cuMemFree(iter->second[k]);
		// Without the copy back: this is the launch that did not finish.
		for (size_t k = 0; k < copiedregions.size(); ++k)
			::cuMemFree(copiedregions[k].device);
	}

	// Makes the device copies of every array met so far, and tells each
	// array's descriptor where its cells are. See copyarrays.
	void FinishCopies()
	{
		if (pendingcopies.empty())
			return;

		std::vector<size_t> order(pendingcopies.size());
		for (size_t k = 0; k < order.size(); ++k)
			order[k] = k;
		std::sort(order.begin(), order.end(), [this](size_t a, size_t b)
			{ return pendingcopies[a].low < pendingcopies[b].low; });

		// Ranges that overlap become one. Ranges that only touch stay two:
		// they share no cell, and merging them would make one allocation of
		// what the caller passed as separate arrays.
		std::vector<size_t> regionof(pendingcopies.size(), 0);
		for (size_t k = 0; k < order.size(); ++k)
		{
			const PendingCopy& p = pendingcopies[order[k]];
			if (!copiedregions.empty())
			{
				CopiedRegion& last = copiedregions.back();
				if (p.low < last.low + last.span)
				{
					const size_t end = (size_t)(p.low - last.low) + p.span;
					if (end > last.span)
						last.span = end;
					last.writeback = last.writeback || !p.readonly;
					regionof[order[k]] = copiedregions.size() - 1;
					continue;
				}
			}
			CopiedRegion region;
			region.low = p.low;
			region.span = p.span;
			region.device = 0;
			region.writeback = !p.readonly;
			copiedregions.push_back(region);
			regionof[order[k]] = copiedregions.size() - 1;
		}

		for (size_t k = 0; k < copiedregions.size(); ++k)
		{
			CopiedRegion& region = copiedregions[k];
			if (CUDA_SUCCESS != ::cuMemAlloc(&(region.device), region.span))
			{
				region.device = 0;
				CUDAKernelWriter::PushError("Could not allocate " + std::to_string(region.span) +
					" bytes of device memory for a numpy argument; arrays=\"map\" needs none");
				throw 1;
			}
			if (CUDA_SUCCESS != ::cuMemcpyHtoD(region.device, region.low, region.span))
			{
				CUDAKernelWriter::PushError("Could not copy a numpy argument to the device");
				throw 1;
			}
		}

		for (size_t k = 0; k < pendingcopies.size(); ++k)
		{
			const PendingCopy& p = pendingcopies[k];
			const CopiedRegion& region = copiedregions[regionof[k]];
			// The descriptor begins with the data pointer, which is the
			// device address matching buf -- inside the range, not at its
			// start, for a view with a negative stride.
			const CUdeviceptr cells = region.device + (CUdeviceptr)(p.low - region.low) -
				(CUdeviceptr)p.minoff;
			if (CUDA_SUCCESS != ::cuMemcpyHtoD(p.descriptor, &cells, sizeof(void*)))
			{
				CUDAKernelWriter::PushError("Could not copy a numpy argument's shape to the device");
				throw 1;
			}
		}
		pendingcopies.clear();
	}

	// Brings back what the kernel wrote, and releases the device copies.
	//
	// A read-only array is not brought back: nothing the kernel was entitled
	// to write is in it, and the copy is most of what an input costs. That
	// is how a caller says "this one is an input" -- a.flags.writeable =
	// False -- in numpy's own words rather than in a new argument.
	void CopyBack()
	{
		bool failed = false;
		for (size_t k = 0; k < copiedregions.size(); ++k)
		{
			const CopiedRegion& region = copiedregions[k];
			if (region.writeback &&
				(CUDA_SUCCESS != ::cuMemcpyDtoH(region.low, region.device, region.span)))
				failed = true;
			::cuMemFree(region.device);
		}
		copiedregions.clear();
		if (failed)
		{
			CUDAKernelWriter::PushError("Could not copy a numpy argument back from the device");
			throw 1;
		}
	}

	void FreeGarbage(PyObject* item)
	{
		for (auto iter = mappeddata[item].begin(); iter != mappeddata[item].end(); ++iter)
		{
			UnMapData(*iter);
		}
		mappeddata.erase(item);
		for (auto iter = hostgarbage[item].begin(); iter != hostgarbage[item].end(); ++iter)
		{
			::free(*iter);
		}
		hostgarbage.erase(item);
		for (auto iter = devicegarbage[item].begin(); iter != devicegarbage[item].end(); ++iter)
		{
			::cuMemFree(*iter);
		}
		devicegarbage.erase(item);
	}

	void* MapNumpyArray(PyObject* item, int* ndim_out, int* dtype_out)
	{
		// The rank is read before the cache is consulted, so that a cache hit
		// still reports it -- the caller needs it for the type tag, which is
		// where the device side learns how many axes to expect.
		//
		// The dtype is read here for the same reason, from the array's own
		// descriptor rather than from the buffer, because the buffer is only
		// fetched on a miss.
		int ndim = 0;
		{
			PyObject* nd = PyObject_GetAttrString(item, "ndim");
			if ((nd == nullptr) || !PyLong_Check(nd))
			{
				Py_XDECREF(nd);
				PyErr_Clear();
				CUDAKernelWriter::PushError("A numpy argument has no usable ndim");
				throw 1;
			}
			ndim = (int)PyLong_AsLong(nd);
			Py_DECREF(nd);
		}
		if ((ndim < 1) || (ndim > MAX_NUMPY_DIM))
		{
			CUDAKernelWriter::PushError("A numpy argument has an unsupported number of axes");
			throw 1;
		}
		*ndim_out = ndim;

		// dtype.char and dtype.itemsize, which are what the buffer's format and
		// itemsize would say -- asked of the array so that a cache hit still
		// reports the dtype, the way it already reports the rank.
		{
			PyObject* descr = PyObject_GetAttrString(item, "dtype");
			if (descr == nullptr)
			{
				PyErr_Clear();
				CUDAKernelWriter::PushError("A numpy argument has no usable dtype");
				throw 1;
			}
			// dtype.char is 'd' for '>f8' as well as for '<f8', so a
			// big-endian array matched the table and was read byte-swapped,
			// with no error. The device reads native order and nothing else.
			PyObject* native = PyObject_GetAttrString(descr, "isnative");
			const bool swapped = (native != nullptr) && (PyObject_IsTrue(native) == 0);
			Py_XDECREF(native);
			PyErr_Clear();
			if (swapped)
			{
				Py_DECREF(descr);
				CUDAKernelWriter::PushError("A numpy argument is not in native byte order; "
					"convert it with a.astype(a.dtype.newbyteorder('='))");
				throw 1;
			}
			PyObject* ch = PyObject_GetAttrString(descr, "char");
			PyObject* isz = PyObject_GetAttrString(descr, "itemsize");
			Py_DECREF(descr);
			if ((ch == nullptr) || !PyUnicode_Check(ch) || (isz == nullptr) || !PyLong_Check(isz))
			{
				Py_XDECREF(ch);
				Py_XDECREF(isz);
				PyErr_Clear();
				CUDAKernelWriter::PushError("A numpy argument's dtype does not describe itself");
				throw 1;
			}
			const char* name = PyUnicode_AsUTF8(ch);
			const size_t itemsize = (size_t)PyLong_AsSize_t(isz);
			int nformats = 0;
			const npformat* formats = NumpyFormats(&nformats);
			int dtype = -1;
			for (int k = 0; k < nformats; ++k)
			{
				if ((name == nullptr) || (::strcmp(name, formats[k].format) != 0))
					continue;
				// continue, not break: a code can appear more than once with
				// different widths, and the row that matches both is the
				// answer. A code whose width matches no row falls out of the
				// loop with dtype still -1 and is refused below, which is what
				// the break was there for.
				if (itemsize != formats[k].itemsize)
					continue;
				dtype = (int)(formats[k].dtype);
				break;
			}
			std::string shown = (name == nullptr) ? std::string("?") : std::string(name);
			Py_DECREF(ch);
			Py_DECREF(isz);
			if (dtype < 0)
			{
				CUDAKernelWriter::PushError("A numpy argument has a dtype no kernel can hold: '" +
					shown + "'");
				throw 1;
			}
			*dtype_out = dtype;
		}

		auto found = ghosts.find(item);
		if (found != ghosts.end())
			return (void*)((*found).second);

		// PyObject_GetBuffer with PyBUF_STRIDES, not the array's .data
		// attribute. .data builds a memoryview, and a memoryview only exists
		// for a C-contiguous array -- so a[::2], a.T and a column of a 2D array
		// were all refused here, by a message that said so, even though the
		// device side has per-axis byte strides and needs nothing else.
		//
		// PyBUF_STRIDES and not PyBUF_WRITABLE: a read-only array was writable
		// through the old path too, since nothing checked the memoryview's
		// flag, and refusing it here would be a new refusal rather than a fix.
		Py_buffer view;
		if (PyObject_GetBuffer(item, &view, PyBUF_STRIDES) != 0)
		{
			PyErr_Clear();
			CUDAKernelWriter::PushError("Could not get a strided buffer for a numpy argument");
			throw 1;
		}
		Py_buffer* data = &view;

		struct Released
		{
			Py_buffer* v;
			~Released() { PyBuffer_Release(v); }
		} released = { data };
		(void)released;

		// What used to be here was a refusal of anything but float64, because
		// the device side read every cell as a double. It reads the dtype out
		// of the type tag now, so the width has already been settled against
		// the array's own descriptor above; all that is left is that the buffer
		// describes elements at all.
		if (data->itemsize <= 0)
		{
			CUDAKernelWriter::PushError("A numpy argument's buffer reports no item size");
			throw 1;
		}
		if ((data->ndim != ndim) || (data->shape == nullptr) || (data->strides == nullptr))
		{
			CUDAKernelWriter::PushError("A numpy argument's buffer does not describe its shape");
			throw 1;
		}

		// The host range the array actually occupies, which is not data->len.
		// len is the logical size -- the element count times the item size --
		// and a strided view spans more memory than that: a[::2] of a thousand
		// doubles reports 4000 bytes and reaches across 8000. Page-locking only
		// the first 4000 and then striding by 16 walks off the end of the
		// mapping.
		//
		// Each axis reaches offsets 0, s, 2s ... (n-1)s from buf, so the lowest
		// and highest the whole array reaches are the sums of the negative and
		// of the positive extents. A negative stride -- a[::-1] -- makes buf
		// the highest address rather than the lowest, which is why the low end
		// is computed rather than assumed to be buf.
		int64_t minoff = 0;
		int64_t maxoff = 0;
		for (int k = 0; k < ndim; ++k)
		{
			if (data->shape[k] <= 0)
			{
				CUDAKernelWriter::PushError("A numpy argument has an empty axis; "
					"there is no memory to map");
				throw 1;
			}
			const int64_t extent = ((int64_t)(data->shape[k]) - 1) * (int64_t)(data->strides[k]);
			if (extent < 0)
				minoff += extent;
			else
				maxoff += extent;
		}
		char* low = (char*)(data->buf) + minoff;
		const size_t span = (size_t)(maxoff - minoff) + (size_t)(data->itemsize);

		// { char* data; npshape shape[ndim]; } -- the strides come from numpy,
		// so the device side reads the array correctly whatever its layout. The
		// pointer is a char* on both sides: the strides are in bytes and so is
		// every offset computed from them.
		const size_t arsize = sizeof(void*) + (size_t)ndim * sizeof(npshape);
		std::vector<unsigned char> ar(arsize, 0);

		// The whole range is page-locked from its low end, and the device
		// pointer the kernel gets is the one matching buf -- which for a
		// reversed view sits inside the mapping rather than at its start.
		//
		// With arrays="copy" nothing is mapped and the pointer is left null
		// here: FinishCopies fills it in once it knows which arrays share
		// memory.
		char* mapped = nullptr;
		if (!copyarrays)
		{
			char* mappedlow = (char*)MapData(low, span);
			if (mappedlow == nullptr)
			{
				CUDAKernelWriter::PushError("Could not page-lock a numpy argument's memory");
				throw 1;
			}
			// Recorded as soon as it exists, so that a failure below still
			// unregisters it. The low end is what was registered, so it is
			// what has to be unregistered.
			mappeddata[item].push_back(low);
			mapped = mappedlow - minoff;
		}
		::memcpy(&(ar[0]), &mapped, sizeof(void*));
		for (int k = 0; k < ndim; ++k)
		{
			npshape s;
			s.stride = (int64_t)(data->strides[k]);
			s.shape = (int64_t)(data->shape[k]);
			::memcpy(&(ar[sizeof(void*) + (size_t)k * sizeof(npshape)]), &s, sizeof(npshape));
		}

		CUdeviceptr d_ar;
		if (CUDA_SUCCESS != ::cuMemAlloc(&d_ar, arsize))
		{
			CUDAKernelWriter::PushError("Could not allocate device memory for a numpy argument's shape");
			throw 1;
		}
		// no host garbage as we do ZeroCopy.
		devicegarbage[item].push_back(d_ar);
		if (CUDA_SUCCESS != ::cuMemcpyHtoD(d_ar, &(ar[0]), arsize))
		{
			CUDAKernelWriter::PushError("Could not copy a numpy argument's shape to the device");
			throw 1;
		}

		if (copyarrays)
		{
			PendingCopy pending;
			pending.descriptor = d_ar;
			pending.low = low;
			pending.span = span;
			pending.minoff = minoff;
			pending.readonly = (data->readonly != 0);
			pendingcopies.push_back(pending);
		}

		ghosts[item] = d_ar;
		return (void*)d_ar;
	}

	void UnMapList(PyObject* item)
	{
		int64_t len = (int64_t)PyList_Size(item);
		thing* data = (thing*)hostgarbage[item][0];
		for (int64_t k = 0; k < len; ++k)
		{
			// read-back data
			switch (data[k]._type)
			{
			case pytype::py_int:
				// The whole 64 bits it was marshalled with. Read back through
				// the 32-bit _int, [1, 2**40] came home as [1, 0] whether or
				// not the kernel had touched it.
				if (PyList_SetItem(item, k, PyLong_FromLongLong(data[k]._longlong)) != 0)
					throw HybridPythonResult::MARSHALLING_ERROR;
				break;
			case pytype::py_double:
				if (PyList_SetItem(item, k, PyFloat_FromDouble(data[k]._double)) != 0)
					throw HybridPythonResult::MARSHALLING_ERROR;
				break;
			case pytype::py_complex:
				if (PyList_SetItem(item, k, PyComplex_FromDoubles(data[k]._reim[0], data[k]._reim[1])) != 0)
					throw HybridPythonResult::MARSHALLING_ERROR;
				break;
			case pytype::py_bool:
				if (PyList_SetItem(item, k, PyBool_FromLong(data[k]._bool)) != 0)
					throw HybridPythonResult::MARSHALLING_ERROR;
				break;
			#if 0 // TODO: implement function pointer retrieval ??
			case pytype::py_funcptr:
				// for debugging purposes... TODO : remove ! => don't unmarshal this way !!
				if (PyList_SetItem(item, k, PyLong_FromLong((int64_t)(data[k]._func.ptr))) != 0)
					throw HybridPythonResult::MARSHALLING_ERROR;
				break;
			#endif
			default:
				UnMarshal(PyList_GetItem(item,k));
			}
		}
	}

	void* MapList(PyObject* item) // -- static mapping... => cannot modify list length
	{
		auto found = ghosts.find(item);
		if (found != ghosts.end())
			return (void*)((*found).second);

		if (!PyList_Check(item))
			throw HybridPythonResult::INVALID_ARGUMENT;

		CUdeviceptr d_ar;
		if (CUDA_SUCCESS != ::cuMemAlloc(&d_ar, sizeof(pylist)))
			throw HybridPythonResult::MARSHALLING_ERROR;
		ghosts[item] = d_ar; // a list may hold itself ?
		devicegarbage[item].push_back(d_ar);

		int64_t len = (int64_t)PyList_Size(item);

		// calloc, because FreeGarbage releases it with free -- it was
		// new[]. One cell at least, so an empty sequence still has an
		// address to page-lock.
		thing* data = (thing*)::calloc((size_t)(len > 0 ? len : 1), sizeof(thing));
		if (data == nullptr)
			throw HybridPythonResult::MARSHALLING_ERROR;
		hostgarbage[item].push_back(data);
		for (int64_t k = 0; k < len; ++k)
		{
			MarshalForType("hybpython::thing", PyList_GetItem(item,k), (char*)(data + k));
		}

		pylist res;
		// first entry is the size
		res._size = len;
		// second entry is an array of thing
		res.data = (thing*)MapData(data, (size_t)(len > 0 ? len : 1) * sizeof(thing));
		if (res.data == nullptr)
		{
			CUDAKernelWriter::PushError("Could not page-lock a list or tuple argument's memory");
			throw 1;
		}
		mappeddata[item].push_back(data);

		if (CUDA_SUCCESS != ::cuMemcpyHtoD(d_ar, &res, 2 * sizeof(int64_t)))
			throw HybridPythonResult::MARSHALLING_ERROR;

		return (void*)d_ar;
	}

	void UnMapTuple(PyObject* item)
	{
		// well tuples seem immutable...
	}

	void* MapTuple(PyObject* item)
	{
		auto found = ghosts.find(item);
		if (found != ghosts.end())
			return (void*)((*found).second);

		if (!PyTuple_Check(item))
			throw HybridPythonResult::INVALID_ARGUMENT;

		CUdeviceptr d_ar;
		if (CUDA_SUCCESS != ::cuMemAlloc(&d_ar, sizeof(pylist)))
			throw HybridPythonResult::MARSHALLING_ERROR;
		ghosts[item] = d_ar; // a list may hold itself ?
		devicegarbage[item].push_back(d_ar);

		int64_t len = (int64_t)PyTuple_Size(item);

		// calloc, because FreeGarbage releases it with free -- it was
		// new[]. One cell at least, so an empty sequence still has an
		// address to page-lock.
		thing* data = (thing*)::calloc((size_t)(len > 0 ? len : 1), sizeof(thing));
		if (data == nullptr)
			throw HybridPythonResult::MARSHALLING_ERROR;
		hostgarbage[item].push_back(data);
		for (int64_t k = 0; k < len; ++k)
		{
			MarshalForType("hybpython::thing", PyTuple_GetItem(item, k), (char*)(data + k));
		}

		pylist res;
		// first entry is the size
		res._size = len;
		// second entry is an array of thing
		res.data = (thing*)MapData(data, (size_t)(len > 0 ? len : 1) * sizeof(thing));
		if (res.data == nullptr)
		{
			CUDAKernelWriter::PushError("Could not page-lock a list or tuple argument's memory");
			throw 1;
		}
		mappeddata[item].push_back(data);

		if (CUDA_SUCCESS != ::cuMemcpyHtoD(d_ar, &res, 2 * sizeof(int64_t)))
			throw HybridPythonResult::MARSHALLING_ERROR;

		return (void*)d_ar;
	}

	// A lambda keeps what it was transcoded to on itself, under
	// __hybrid_cuda__. That copy is only good for the target this launcher
	// runs -- CUDA -- so one transcoded for another target, or before the
	// dict said which, is transcoded again.
	static bool LambdaTranscodedFor(PyObject* item, const TargetDialect* dialect)
	{
		PyObject* cached = PyObject_GetAttrString(item, "__hybrid_cuda__");
		if (cached == nullptr)
		{
			PyErr_Clear();
			return false;
		}
		PyObject* target = PyDict_Check(cached) ? PyDict_GetItemString(cached, "target") : nullptr;
		const char* name = (target != nullptr && PyUnicode_Check(target)) ? PyUnicode_AsUTF8(target) : nullptr;
		const bool same = (name != nullptr) && (::strcmp(name, dialect->name) == 0);
		Py_DECREF(cached);
		PyErr_Clear();
		return same;
	}

	std::string GetFunctionOrLambdaDeviceName(PyObject* item)
	{
		if (!LambdaTranscodedFor(item, DefaultDialect()))
		{
			CUDAKernelWriter::BuildLambda(item, DefaultDialect());
		}
		PyObject* hybridcudadict = PyObject_GetAttrString(item, "__hybrid_cuda__");
		if (hybridcudadict == nullptr)
			throw HybridPythonResult::INTERNAL_ERROR_PROCESSING_LAMBDA;
		// add source code 
		PyObject* cudasourcecodepython = PyDict_GetItemString(hybridcudadict, "cuda");
		std::string cudasourcestring = CUDAKernelWriter::TO_STRING(cudasourcecodepython);
		functioncudacode[item] = cudasourcestring;
		
		PyObject* lambdapointername = PyDict_GetItemString(hybridcudadict, "lambdapointername");
		if (lambdapointername == nullptr)
		{
			throw HybridPythonResult::CANNOT_FIND_LAMBDA_POINTER_NAME;
		}
		return CUDAKernelWriter::TO_STRING(lambdapointername);
	}

	char* MarshalForType(const std::string& expectedType, PyObject* item, char* current)
	{
		// A numpy scalar is marshalled as the Python value it holds. The
		// value is copied into `current` before this returns, so holding the
		// reference for the length of the call is enough.
		struct Unboxed
		{
			PyObject* o;
			~Unboxed() { Py_XDECREF(o); }
		} unboxed = { UnboxNumpyScalar(item) };
		if (unboxed.o != nullptr)
			item = unboxed.o;

		if (::strcmp(expectedType.c_str(), "hybpython::pylong") == 0)
		{
			int64_t val;
			if (PyLong_Check(item))
			{
				val = PyLong_AsLongLong(item);
				*((int64_t*)current) = val;
				return current + sizeof(int64_t) ;
			}
			else
				throw HybridPythonResult::NOT_IMPLEMENTED;
		}
		// What a parameter annotated `n: int` or `x: float` is typed as. The
		// transcoder accepted both and emitted them, but nothing here could
		// pass one, so an annotated kernel compiled and then failed at every
		// launch with "Error marshalling parameter". Each takes an 8-byte slot,
		// as pylong does, so the parameters after it stay aligned.
		else if (::strcmp(expectedType.c_str(), "int") == 0)
		{
			if (!PyLong_Check(item))
				throw HybridPythonResult::NOT_IMPLEMENTED;
			int overflow = 0;
			long long val = PyLong_AsLongLongAndOverflow(item, &overflow);
			if ((overflow != 0) || (val < INT_MIN) || (val > INT_MAX))
			{
				PyErr_Clear();
				CUDAKernelWriter::PushError("An argument for an `int` parameter does not fit in 32 bits");
				throw 1;
			}
			*((int*)current) = (int)val;
			return current + sizeof(int64_t);
		}
		else if (::strcmp(expectedType.c_str(), "double") == 0)
		{
			if (!(PyFloat_Check(item) || PyLong_Check(item)))
				throw HybridPythonResult::NOT_IMPLEMENTED;
			*((double*)current) = PyFloat_AsDouble(item);
			if (PyErr_Occurred())
				throw HybridPythonResult::NOT_IMPLEMENTED;
			return current + sizeof(double);
		}
		// A parameter annotated NDArray[numpy.float32]. The kernel reads its
		// cells as that type without looking at the tag, so an array of
		// another dtype has to be turned away here, by name, rather than read
		// as numbers it does not hold.
		else if (expectedType.compare(0, 19, "hybpython::nparray<") == 0)
		{
			const std::string celltype = expectedType.substr(19, expectedType.size() - 20);
			const nptyped* wanted = TypedArrayOf(0, &celltype);
			if (wanted == nullptr)
				throw HybridPythonResult::NOT_IMPLEMENTED;
			if (!IsInstanceNamed(item, "numpy.ndarray"))
			{
				CUDAKernelWriter::PushError(std::string("A parameter annotated NDArray[") +
					wanted->numpyname + "] was given a " + Py_TYPE(item)->tp_name +
					", not a numpy array");
				throw 1;
			}
			char* next = MarshalForType("hybpython::thing", item, current);
			const int given = (((thing*)current)->_type & pytype::py_numpyndarray_dtypemask) >>
				(int)(pytype::py_numpyndarray_dtypeshift);
			if (given != (int)(wanted->dtype))
			{
				const nptyped* got = TypedArrayOf(given, nullptr);
				CUDAKernelWriter::PushError(std::string("A parameter annotated NDArray[") +
					wanted->numpyname + "] was given an array of " +
					((got != nullptr) ? got->numpyname : "another dtype") +
					"; convert it with a.astype(numpy." + wanted->numpyname +
					"), or change the annotation");
				throw 1;
			}
			return next;
		}
		else if (::strcmp(expectedType.c_str(), "hybpython::thing") == 0)
		{
			thing t;
			if (::strcmp(item->ob_type->tp_name, "int") == 0)
			{
				t._type = pytype::py_int;
				t._longlong = PyLong_AsLongLong(item);
				*((thing*)current) = t;
				return current + sizeof(thing);
			}
			else if (::strcmp(item->ob_type->tp_name, "float") == 0)
			{
				t._type = pytype::py_double;
				t._double = PyFloat_AsDouble(item);
				*((thing*)current) = t;
				return current + sizeof(thing);
			}
			else if (::strcmp(item->ob_type->tp_name, "complex") == 0)
			{
				t._type = pytype::py_complex;
				t._reim[0] = PyComplex_RealAsDouble(item);
				t._reim[1] = PyComplex_ImagAsDouble(item);
				*((thing*)current) = t;
				return current + sizeof(thing);
			}
			else if (IsInstanceNamed(item, "numpy.ndarray"))
			{
				// The rank goes in the low bits of the tag, which is how the
				// device side tells a one-axis array from a two-axis one. It was
				// hardcoded to 1, so a 2D array arrived claiming to be 1D and
				// out[i] read the first element of row i.
				// The dtype goes in the next eight bits, which is how the
				// device side tells a float32 cell from a float64 one. Before
				// that, anything but float64 was refused outright.
				int ndim = 0;
				int dtype = 0;
				t._ptr = MapNumpyArray(item, &ndim, &dtype);
				t._type = (pytype)(pytype::py_numpyndarray_base |
					((dtype << (int)(pytype::py_numpyndarray_dtypeshift)) &
						pytype::py_numpyndarray_dtypemask) |
					(ndim & pytype::py_numpyndarray_dimmask));
				*((thing*)current) = t;
				return current + sizeof(thing);
			}
			else if (::strcmp(item->ob_type->tp_name, "list") == 0)
			{
				t._type = pytype::py_list;
				t._ptr = MapList(item);
				*((thing*)current) = t;
				return current + sizeof(thing);
			}
			else if (::strcmp(item->ob_type->tp_name, "tuple") == 0)
			{
				t._type = pytype::py_tuple;
				t._ptr = MapTuple(item);
				*((thing*)current) = t;
				return current + sizeof(thing);
			}
			else if (::strcmp(item->ob_type->tp_name, "bool") == 0)
			{
				t._type = pytype::py_bool;
				t._bool = (item == Py_True) ? 1 : 0; // TODO ? check false ???
				*((thing*)current) = t;
				return current + sizeof(thing);
			}
			else if (::strcmp(item->ob_type->tp_name, "function") == 0)
			{
				
				// check if capture is not null
				PyObject* capture = PyObject_GetAttrString(item, "__closure__");
				// The function keeps its closure alive; this reference is
				// not needed past the test.
				Py_XDECREF(capture);
				if ((capture != nullptr) && (capture != Py_None))
				{	
					t._type = pytype::py_lambda;
					t._lambda.ptr = 0; // TO BE ASSIGNED LATER.
					// marshal closure -- capture should be a tuple !
					t._lambda.capture = MapTuple(capture);
					thing* ptr = (thing*)current;
					// get function or lambda name 
					devicelinktable[GetFunctionOrLambdaDeviceName(item)].push_back(&(ptr->_func.ptr));
					*ptr = t;
				} else {
					thing* ptr = (thing*)current;
					t._type = pytype::py_funcptr;
					t._func.ptr = 0; // TO BE ASSIGNED LATER.
					// get function or lambda name 
					devicelinktable[GetFunctionOrLambdaDeviceName(item)].push_back(&(ptr->_func.ptr));
					*ptr = t;
				}
				return current + sizeof(thing);
			}
			else if (::strcmp(item->ob_type->tp_name, "cell") == 0)
			{
				// simply return its contents (is this boxing ??)
				PyObject* contents = PyObject_GetAttrString(item, "cell_contents");
				if (contents == nullptr)
				{
					// An empty cell: the captured name was never assigned.
					PyErr_Clear();
					CUDAKernelWriter::PushError("A lambda captures a name that has no value yet");
					throw 1;
				}
				struct Held { PyObject* o; ~Held() { Py_DECREF(o); } } held = { contents };
				(void)held;
				return MarshalForType(expectedType, contents, current);
			}
			else
				throw HybridPythonResult::NOT_IMPLEMENTED;
		}
		else
			throw HybridPythonResult::NOT_IMPLEMENTED;
	}

	void UnMarshal(PyObject* item)
	{
		if (ghosts.find(item) == ghosts.end()) return;
		if (IsInstanceNamed(item, "numpy.ndarray"))
		{
			FreeGarbage(item);
			ghosts.erase(item);
		} 
		else if (::strcmp(item->ob_type->tp_name, "list") == 0)
		{
			ghosts.erase(item); // in case it self-refs
			UnMapList(item);
			FreeGarbage(item);
		}
		else if (::strcmp(item->ob_type->tp_name, "tuple") == 0)
		{
			ghosts.erase(item);
			UnMapTuple(item);
			FreeGarbage(item);
		}
		else
		{
			// GHOST NOT FOUND !!!
			throw HybridPythonResult::MARSHALLING_ERROR;
		}
	}
};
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