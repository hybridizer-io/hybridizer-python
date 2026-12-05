// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
// LINKING ISSUE !! 
// >>> import hybridizer
// Fatal Python error : PyThreadState_Get: no current thread

#include "core/ImportPython.h"

#include "transcoder/CUDAKernelWriter.h"
#include "transcoder/Hybridizer.h"

#include "core/HybridPythonResult.h"

#include "runtime/Backend.h"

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
static PyObject* SetBackendError(const char* what, const hybpy::Status& status,
	const char* hint = nullptr)
{
	const char* label = hybpy::ActiveBackend().codeLabel();
	if ((hint == nullptr) && (status.kind == hybpy::Status::NoContext))
		hint = "nothing is initialised on this thread -- call hybridizer.init() first, "
			"and launch from the thread that called it";
	if (hint != nullptr)
		PyErr_Format(PyExc_RuntimeError, "%s: %s (%s %d); %s", what, status.name.c_str(),
			label, status.code, hint);
	else
		PyErr_Format(PyExc_RuntimeError, "%s: %s (%s %d)", what, status.name.c_str(),
			label, status.code);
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
static PyObject* hybridizer_version(PyObject * self, PyObject *args)
{
	//const char *command;
	int res = 42;

	//if (!PyArg_ParseTuple(args, "s", &command))
	//	return NULL;

	return PyLong_FromLong(res);
}

// The device HYBRIDIZER_DEVICE names into *device, left alone when it is not
// set. False, with a ValueError set, for one that is not a device index.
static bool DeviceFromEnvironment(int* device)
{
	const char* fromenv = ::getenv("HYBRIDIZER_DEVICE");
	if ((fromenv == nullptr) || (*fromenv == '\0'))
		return true;
	char* end = nullptr;
	const long value = ::strtol(fromenv, &end, 10);
	if ((*end != '\0') || (value < 0) || (value > 1 << 20))
	{
		PyErr_Format(PyExc_ValueError, "HYBRIDIZER_DEVICE must be a device index, such as 0, not '%s'", fromenv);
		return false;
	}
	*device = (int)value;
	return true;
}

// Chooses and initialises a backend and a device, which the entry points then
// use: `requested`, else the one HYBRIDIZER_BACKEND names, else the first
// usable; `device`, else HYBRIDIZER_DEVICE, else the one with the most memory
// (runtime/Backends.cpp). Null, with a Python error saying why each candidate
// could not be used, when none could.
static hybpy::Backend* InitBackend(const char* requested, int device, const char* where)
{
	if ((requested == nullptr) || (*requested == '\0'))
	{
		const char* fromenv = ::getenv("HYBRIDIZER_BACKEND");
		requested = ((fromenv != nullptr) && (*fromenv != '\0')) ? fromenv : nullptr;
	}
	if ((device < 0) && !DeviceFromEnvironment(&device))
		return nullptr;
	hybpy::Backend* only = nullptr;
	if (requested != nullptr)
	{
		only = hybpy::BackendNamed(requested);
		if (only == nullptr)
		{
			std::string known;
			for (hybpy::Backend* b : hybpy::AllBackends())
				known += std::string(known.empty() ? "" : ", ") + b->name();
			PyErr_Format(PyExc_ValueError, "%s: unknown backend '%s'; this build knows: %s",
				where, requested, known.c_str());
			return nullptr;
		}
	}
	std::string reasons;
	hybpy::Backend* chosen = hybpy::InitFirstUsable(only, device, &reasons);
	if (chosen == nullptr)
		PyErr_Format(PyExc_RuntimeError, "%s: no backend could be initialised:%s", where, reasons.c_str());
	return chosen;
}

// A backend for the entry points that need one, chosen as init() would when
// none has been: so that init() is optional. False with a Python error set.
static bool EnsureBackend(const char* where)
{
	return hybpy::HasActiveBackend() || (InitBackend(nullptr, -1, where) != nullptr);
}

// The dialect a `target` keyword names; when there is none, the backend in
// use, choosing one as init() would if none has been -- and CUDA's when no
// backend can be initialised, since transcoding needs no GPU. Null, with the
// Python exception set, for a name this build does not know: refused here,
// before anything is transcoded, rather than as a compile error later.
static const TargetDialect* DialectArgument(PyObject* target)
{
	if (target == nullptr || target == Py_None)
	{
		if (!EnsureBackend("processfunction"))
			PyErr_Clear();
		return hybpy::ActiveBackend().dialect();
	}
	if (!PyUnicode_Check(target))
	{
		PyErr_SetString(PyExc_TypeError, "target must be a str, such as \"cuda\"");
		return nullptr;
	}
	const char* name = PyUnicode_AsUTF8(target);
	if (name == nullptr)
		return nullptr;
	// A target is a backend's: its dialect is what the transcoder writes.
	hybpy::Backend* backend = hybpy::BackendNamed(name);
	if (backend == nullptr)
	{
		std::string known;
		for (hybpy::Backend* b : hybpy::AllBackends())
			known += std::string(known.empty() ? "" : ", ") + b->name();
		PyErr_Format(PyExc_ValueError, "unknown target '%s'; this build knows: %s",
			name, known.c_str());
		return nullptr;
	}
	return backend->dialect();
}

// `method` transcoded for `dialect`: the kernel dict, which keeps the function
// under "function" so that compile and launch can transcode it again for
// another backend. A new reference, or null with a Python error set.
static PyObject* Transcode(PyObject* method, const TargetDialect* dialect, const char* where)
{
	try
	{
		// The kernel's names resolve against its own module, not the caller's.
		KernelGlobalsScope scope(method);
		PyObject* kernel = CUDAKernelWriter::BuildModule(method, dialect);
		if ((kernel != nullptr) && PyDict_Check(kernel) &&
			(PyDict_SetItemString(kernel, "function", method) != 0))
		{
			Py_DECREF(kernel);
			return nullptr;
		}
		return kernel;
	}
	catch (HybridPythonResult er)
	{
		char buffer[1024];
		::snprintf(buffer, 1024, "EXCEPTION in PROCESS FUNCTION : (%d)", er);
		SetHybridErrorRaw(buffer);
		return nullptr;
	}
	HYB_CATCH_ALL(where)
}

// processfunction(function, target=None): for the backend in use, or `target`'s
static PyObject* hybridizer_processfunction(PyObject* self, PyObject* args, PyObject* kwargs)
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
	return Transcode(method, dialect, "processfunction");
}

// The kernel's target name, or null for a kernel that does not say.
static const char* KernelTarget(PyObject* kernel)
{
	PyObject* target = PyDict_GetItemString(kernel, "target");
	return ((target != nullptr) && PyUnicode_Check(target)) ? PyUnicode_AsUTF8(target) : nullptr;
}

// A kernel transcoded for another backend than the one in use, transcoded
// again for it, in place, from the function processfunction kept: the dict
// is emptied and refilled, so what it held for the other backend goes. False
// with a Python error set; a kernel with no function to transcode from is
// refused, by its target's name.
static bool MatchActiveBackend(PyObject* kernel, const char* where)
{
	hybpy::Backend& backend = hybpy::ActiveBackend();
	const char* target = KernelTarget(kernel);
	if ((target == nullptr) || (::strcmp(target, backend.name()) == 0))
		return true;
	PyObject* function = PyDict_GetItemString(kernel, "function");
	if (function == nullptr)
	{
		PyErr_Format(PyExc_ValueError, "%s: the kernel was transcoded for %s, and the backend is %s",
			where, target, backend.name());
		return false;
	}
	Py_INCREF(function);   // the dict that holds it is about to be emptied
	PyObject* fresh = Transcode(function, backend.dialect(), where);
	Py_DECREF(function);
	if (fresh == nullptr)
		return false;
	PyDict_Clear(kernel);
	const bool ok = (PyDict_Update(kernel, fresh) == 0);
	Py_DECREF(fresh);
	return ok;
}

// processlambda(function, target="cuda")
static PyObject* hybridizer_processlambda(PyObject* self, PyObject* args, PyObject* kwargs)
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

static PyObject* hybridizer_disassemble(PyObject* self, PyObject* args)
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


// Directory holding the hybridizer package, so the runtime headers can be
// found relative to it rather than at an absolute path.
static std::string ModuleDirectory()
{
	PyObject* mod = PyImport_ImportModule("hybridizer");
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
	"hybpython.hip.h",     // the HIP prelude
	"hybpython.metal.h",   // the Metal prelude
	"hyb_double.metal.h",  // binary64 in software, which the Metal prelude includes
	"hybpython.core.h",    // the Python semantics, shared by every target
};

// The directory the runtime headers are in: hybridizer/include, or the
// directory of HYBRIDIZER_HYBPYTHON_CUH, which names hybpython.cuh itself.
//
// This used to fopen an absolute path on the original developer's W: drive and
// never checked the result, so on any other machine fseek(nullptr) took the
// interpreter down with a segfault inside cudajitcode.
static std::string RuntimeHeaderDirectory()
{
	std::vector<std::string> candidates;

	const char* override_path = ::getenv("HYBRIDIZER_HYBPYTHON_CUH");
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
	    "could not read hybpython.cuh; set HYBRIDIZER_HYBPYTHON_CUH. Tried:" + tried);
	throw HybridPythonResult::NOT_IMPLEMENTED;
}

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

// The kernel's generated source: "source", or "cuda", which is what it was
// called before there was more than one target.
static PyObject* KernelSource(PyObject* kernel)
{
	PyObject* source = PyDict_GetItemString(kernel, "source");
	if ((source == nullptr) || !PyUnicode_Check(source))
		source = PyDict_GetItemString(kernel, "cuda");
	return ((source != nullptr) && PyUnicode_Check(source)) ? source : nullptr;
}

// Source to the backend's intermediate form, in the kernel dict: "intermediate"
// and "log", and under CUDA also "ptx" and "nvrtclog", the names they have
// always had. `boundscheck` false compiles without the runtime's index check,
// and the choice is recorded so that launch knows whether there is anything to
// read back and compiles the kernel's lambdas the same way. False with a
// Python error set on failure.
static bool JitKernel(PyObject* kernel, bool boundscheck, const char* where, bool autoBackend = false)
{
	// Checked, because PyDict_GetItemString on something that is not a dict
	// and PyUnicode_Check on the null a missing key answers are both a
	// segfault: cudajitcode(42) and cudajitcode({}) each ended the interpreter.
	if (!PyDict_Check(kernel))
	{
		PyErr_Format(PyExc_TypeError, "%s: expected the dict processfunction returns", where);
		return false;
	}
	// compile chooses a backend if none has been, and transcodes the kernel
	// again if it was written for another; cudajitcode, CUDA's own, does not.
	if (autoBackend && !EnsureBackend(where))
		return false;
	if (!MatchActiveBackend(kernel, where))
		return false;
	PyObject* sourceString = KernelSource(kernel);
	if (sourceString == nullptr)
	{
		PyErr_SetString(PyExc_RuntimeError, "could not find cuda source code in result");
		return false;
	}
	hybpy::Backend& backend = hybpy::ActiveBackend();

	const std::string source = CUDAKernelWriter::TO_STRING(sourceString);
	std::map<std::string, std::string> headers = GetHybPythonHeaders();

	if (PyDict_SetItemString(kernel, "boundscheck", boundscheck ? Py_True : Py_False) != 0)
		return false;

	std::string intermediate, log;
	backend.compile(source, headers, KernelDefines(kernel), &intermediate, &log);

	// Text (PTX) as a str, a binary (a HIP code object) as bytes.
	bool stored = SetDictString(kernel, "log", log);
	if (stored && backend.intermediateIsText())
		stored = SetDictString(kernel, "intermediate", intermediate);
	else if (stored)
	{
		PyObject* bytes = PyBytes_FromStringAndSize(intermediate.data(), (Py_ssize_t)intermediate.size());
		stored = (bytes != nullptr) && (PyDict_SetItemString(kernel, "intermediate", bytes) == 0);
		Py_XDECREF(bytes);
	}
	if (!stored)
		return false;
	if ((::strcmp(backend.name(), "cuda") == 0) &&
		(!SetDictString(kernel, "ptx", intermediate) || !SetDictString(kernel, "nvrtclog", log)))
		return false;

	if (intermediate.empty())
	{
		std::string report = std::string("ERROR compiling for ") + backend.name() + " :\n";
		report.append(log);
		PyErr_SetString(PyExc_RuntimeError, report.c_str());
		return false;
	}
	return true;
}

// The intermediate form to a loadable image: "binary" and "linklog", and under
// CUDA also "cubin" and "linkerinfo". False with a Python error set on failure.
static bool LinkKernel(PyObject* kernel, const char* where)
{
	// Same checks as cudajitcode, for the same reason: ptxlinkcode on a kernel
	// that had not been through cudajitcode segfaulted on the missing key.
	if (!PyDict_Check(kernel))
	{
		PyErr_Format(PyExc_TypeError, "%s: expected the dict cudajitcode returns", where);
		return false;
	}
	// A str (PTX) or bytes (a HIP code object); "ptx" is CUDA's old name.
	PyObject* intermediateObject = PyDict_GetItemString(kernel, "intermediate");
	if ((intermediateObject == nullptr) ||
		!(PyUnicode_Check(intermediateObject) || PyBytes_Check(intermediateObject)))
		intermediateObject = PyDict_GetItemString(kernel, "ptx");
	if ((intermediateObject == nullptr) ||
		!(PyUnicode_Check(intermediateObject) || PyBytes_Check(intermediateObject)))
	{
		PyErr_Format(PyExc_RuntimeError,
			"%s: nothing compiled in this kernel -- call compile on it", where);
		return false;
	}

	hybpy::Backend& backend = hybpy::ActiveBackend();
	const std::string intermediate = PyBytes_Check(intermediateObject)
		? std::string(PyBytes_AS_STRING(intermediateObject), (size_t)PyBytes_GET_SIZE(intermediateObject))
		: CUDAKernelWriter::TO_STRING(intermediateObject);
	std::string image, infolog, errorlog;
	backend.link(intermediate, &image, &infolog, &errorlog);
	if (image.empty())
	{
		std::string report("ERROR in module generation :\n");
		report.append(errorlog);
		PyErr_SetString(PyExc_RuntimeError, report.c_str());
		return false;
	}

	// bytes, which own their memory. This was a memoryview over the
	// linker's buffer, kept alive by never destroying the linker.
	PyObject* binary = PyBytes_FromStringAndSize(image.data(), (Py_ssize_t)image.size());
	if (binary == nullptr)
		return false;
	bool stored = (PyDict_SetItemString(kernel, "binary", binary) == 0) &&
		SetDictString(kernel, "linklog", infolog);
	if (stored && (::strcmp(backend.name(), "cuda") == 0))
		stored = (PyDict_SetItemString(kernel, "cubin", binary) == 0) &&
			SetDictString(kernel, "linkerinfo", infolog);
	Py_DECREF(binary);
	return stored;
}

// cudajitcode(hc, boundscheck=True): the first half of compile, under CUDA's
// name for it. hybridizer.cuda.cudajitcode.
static PyObject* hybridizer_cudajitcode(PyObject* self, PyObject* args)
{
	PyObject* dict;
	int boundscheck = 1;
	if (!PyArg_ParseTuple(args, "O|p", &dict, &boundscheck))
		return NULL;

	// Every other entry point had a handler and this one had none, so anything
	// thrown here reached the C boundary and called terminate.
	try
	{
		if (!JitKernel(dict, boundscheck != 0, "cudajitcode"))
			return nullptr;
		// since we reuse kernel, increase ref
		Py_XINCREF(dict);
		return dict;
	}
	HYB_CATCH_ALL("cudajitcode")
}

// ptxlinkcode(hc): the second half of compile, under CUDA's name for it.
static PyObject* hybridizer_ptxlinkcode(PyObject* self, PyObject* args)
{
	PyObject* dict;
	if (!PyArg_ParseTuple(args, "O", &dict))
		return NULL;

	try
	{
		if (!LinkKernel(dict, "ptxlinkcode"))
			return nullptr;
		Py_XINCREF(dict);
		return dict;
	}
	HYB_CATCH_ALL("ptxlinkcode")
}

// compile(hc, boundscheck=True): what processfunction returned, made ready to
// launch by the backend that is initialised. The same dict, completed with
// "intermediate", "binary" and the logs.
static PyObject* hybridizer_compile(PyObject* self, PyObject* args, PyObject* kwargs)
{
	static const char* keywords[] = { "kernel", "boundscheck", nullptr };
	PyObject* dict;
	int boundscheck = 1;
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|p:compile",
			const_cast<char**>(keywords), &dict, &boundscheck))
		return nullptr;

	try
	{
		if (!JitKernel(dict, boundscheck != 0, "compile", true) || !LinkKernel(dict, "compile"))
			return nullptr;
		Py_XINCREF(dict);
		return dict;
	}
	HYB_CATCH_ALL("compile")
}

// A kernel's module, kept loaded between launches.
//
// launch used to load the module and -- once it stopped leaking it -- unload
// it again on every call: 1.9 ms for a launch with no array at all, most of
// it the driver building and tearing down the same module. It lives in the
// kernel dict now, in a capsule whose destructor unloads it, so the kernel
// owns it and it goes when the kernel goes.
//
// A module belongs to the context it was loaded in. Two things say whether a
// cached one may still be used:
//  - the backend's id of the current context, which a second initcuda
//    changes -- its context sits on top of the first, and everything loaded
//    before belongs to the one underneath -- and which is what makes a launch
//    from another thread reload rather than use a foreign handle;
//  - what it was loaded from: the image object by identity, held so that its
//    address cannot be reused, or -- for a kernel given lambdas, which is
//    compiled at launch -- the source it was compiled from.
static const char* const CACHED_MODULE_CAPSULE = "hybridizer.module";

struct CachedModule
{
	hybpy::Module* handle;
	hybpy::Backend* backend;   // the one that loaded it, and alone can unload it
	uint64_t context;     // the backend's contextId() when it was loaded
	PyObject* image;      // strong reference, or null on the lambda path
	std::string source;   // empty unless compiled at launch
};

static bool CachedModuleIsLive(const CachedModule* cached)
{
	// Two backends' context ids can coincide: CUDA's first and HIP's are both 1.
	return (cached->backend == &hybpy::ActiveBackend()) && (cached->context != 0) &&
		(cached->context == cached->backend->contextId());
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
	if ((cached->handle != nullptr) && (cached->backend != nullptr) && (cached->context != 0) &&
		(cached->context == cached->backend->contextId()))
		cached->backend->unloadModule(cached->handle);
	Py_XDECREF(cached->image);
	delete cached;
}

// The module cached under `key` if it is still the right one, or null -- in
// which case a stale entry has been dropped, and unloaded if it could be.
static hybpy::Module* FindCachedModule(PyObject* kernel, const char* key, PyObject* image,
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
static bool StoreCachedModule(PyObject* kernel, const char* key, hybpy::Module* handle,
	PyObject* image, const std::string& source)
{
	CachedModule* cached = new CachedModule();
	cached->handle = handle;
	cached->backend = &hybpy::ActiveBackend();
	cached->context = cached->backend->contextId();
	cached->image = image;
	Py_XINCREF(image);
	cached->source = source;

	PyObject* capsule = PyCapsule_New(cached, CACHED_MODULE_CAPSULE, DestroyCachedModule);
	if (capsule == nullptr)
	{
		hybpy::ActiveBackend().unloadModule(handle);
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

// The backend's own status code: 0 when a context is current. A CUresult under
// CUDA, which is what callers have always compared with.
//
// Raises instead when the runtime is not on the machine at all. That used to be
// an ImportError, the extension being linked against the driver and NVRTC; they
// are loaded on first use now, so import works everywhere and this is where
// their absence shows.
static PyObject* hybridizer_initcuda(PyObject* self, PyObject* args)
{
	hybpy::Backend& cuda = hybpy::CudaBackendInstance();
	const hybpy::Status status = cuda.init(0);
	if (status.kind == hybpy::Status::Unavailable)
	{
		PyErr_Format(PyExc_RuntimeError, "initcuda: %s", status.name.c_str());
		return nullptr;
	}
	if (status.ok())
		hybpy::SetActiveBackend(cuda);
	return PyLong_FromLong(status.code);
}

// init(backend=None, device=None): a context on one device of a backend,
// which the other entry points then use. Answers the backend's name.
//
// The backend is the one named, else the one HYBRIDIZER_BACKEND names, else
// the first usable of CUDA, HIP and Metal. The device is the one named, else
// the one HYBRIDIZER_DEVICE names, else the backend's with the most memory.
// Raises, saying why each one could not be used, rather than answering a
// status code as initcuda does. Optional: the first entry point that needs a
// backend chooses one the same way.
static PyObject* hybridizer_init(PyObject* self, PyObject* args, PyObject* kwargs)
{
	static const char* keywords[] = { "backend", "device", nullptr };
	const char* requested = nullptr;
	PyObject* deviceobj = Py_None;
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|zO:init", const_cast<char**>(keywords),
			&requested, &deviceobj))
		return nullptr;
	int device = -1;
	if (deviceobj != Py_None)
	{
		const long value = PyLong_Check(deviceobj) ? PyLong_AsLong(deviceobj) : -1;
		if (PyErr_Occurred() || (value < 0) || (value > 1 << 20))
		{
			PyErr_Clear();
			PyErr_Format(PyExc_ValueError, "init: device must be a device index, such as 0, not %R", deviceobj);
			return nullptr;
		}
		device = (int)value;
	}
	hybpy::Backend* chosen = InitBackend(requested, device, "init");
	return (chosen == nullptr) ? nullptr : PyUnicode_FromString(chosen->name());
}

// devices(): every GPU the usable backends see, as (backend, index, name,
// memory in bytes, architecture, in use), in the order init() tries them --
// so the first is the one init() picks when it can initialise it.
static PyObject* hybridizer_devices(PyObject* self, PyObject* args)
{
	PyObject* list = PyList_New(0);
	if (list == nullptr)
		return nullptr;
	for (hybpy::Backend* backend : hybpy::AllBackends())
	{
		std::string detail;
		if (!backend->available(&detail))
			continue;
		const std::vector<hybpy::DeviceInfo> devices = backend->devices();
		for (int index : hybpy::DeviceOrder(devices))
		{
			const bool active = hybpy::HasActiveBackend() && (&hybpy::ActiveBackend() == backend) &&
				(backend->device() == index);
			PyObject* row = Py_BuildValue("(sisKsN)", backend->name(), index, devices[index].name.c_str(),
				(unsigned long long)devices[index].totalMemory, devices[index].arch.c_str(),
				PyBool_FromLong(active ? 1 : 0));
			if ((row == nullptr) || (PyList_Append(list, row) != 0))
			{
				Py_XDECREF(row);
				Py_DECREF(list);
				return nullptr;
			}
			Py_DECREF(row);
		}
	}
	return list;
}

// _memory_info(): (free, total) bytes of the device the initialised backend
// runs on -- the whole device, other processes included. Internal: what the
// leak test reads, the same way on every backend.
static PyObject* hybridizer_memory_info(PyObject* self, PyObject* args)
{
	size_t freeBytes = 0, totalBytes = 0;
	const hybpy::Status status = hybpy::ActiveBackend().memoryInfo(&freeBytes, &totalBytes);
	if (!status.ok())
		return SetBackendError("_memory_info", status);
	return Py_BuildValue("(KK)", (unsigned long long)freeBytes, (unsigned long long)totalBytes);
}

// backends(): [(name, usable, detail)] for every backend this build has --
// the versions found for a usable one, what is missing for the others.
static PyObject* hybridizer_backends(PyObject* self, PyObject* args)
{
	PyObject* list = PyList_New(0);
	if (list == nullptr)
		return nullptr;
	for (hybpy::Backend* backend : hybpy::AllBackends())
	{
		std::string detail;
		const bool usable = backend->available(&detail);
		PyObject* entry = Py_BuildValue("(sOs)", backend->name(), usable ? Py_True : Py_False,
			detail.c_str());
		if ((entry == nullptr) || (PyList_Append(list, entry) != 0))
		{
			Py_XDECREF(entry);
			Py_DECREF(list);
			return nullptr;
		}
		Py_DECREF(entry);
	}
	return list;
}

#include "runtime/Marshaller.h"
/*

import inspect
import hybridizer
import hello_cudapython
cures = hybridizer.cuda.initcuda()
hc = hybridizer.processfunction(hello_cudapython.kernel)
hc = hybridizer.cuda.cudajitcode(hc)
hc = hybridizer.cuda.ptxlinkcode(hc)

import numpy as np
a = np.ones(10)
b = np.ones(10)
c = np.zeros(10)
hc = hybridizer.launch(hc, 1,1,1, 1,1,1, 0,0,  10, a,b,c)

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
	// -(axis + 1) for an array, -64 for a list or a tuple, -65 for an array
	// that is not what its annotation says (see np_typed_is), and where the
	// target cannot trap or has no 64-bit atomics (Metal), -66 for a TRAP and
	// -67 for an atomic add on a 64-bit cell. The runtime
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
		if (code == -67)
			PyErr_Format(PyExc_TypeError,
				"atomic_add on a 64-bit cell (float64, int64 or uint64): this GPU has no "
				"64-bit atomics -- use a float32 or int32 array (raised on the device in kernel %s)",
				where);
		else if (code == -66)
			PyErr_Format(PyExc_RuntimeError,
				"a thread trapped: a value of the wrong type, or an operation the runtime "
				"cannot do on it; the GPU has no trap, so the kernel ran on and its results "
				"are not to be trusted (raised on the device in kernel %s)", where);
		else if (code == -65)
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

static PyObject* hybridizer_launch(PyObject* self, PyObject* args, PyObject* kwargs)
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
	// A backend chosen if none has been, and a kernel written for another one
	// transcoded again -- and compiled again, if it had been compiled -- before
	// anything is read from the dict, which that refills.
	if (PyDict_Check(kernel))
	{
		if (!EnsureBackend("launch"))
			return nullptr;
		const char* target = KernelTarget(kernel);
		if ((target != nullptr) && (::strcmp(target, hybpy::ActiveBackend().name()) != 0))
		{
			const bool compiled = (PyDict_GetItemString(kernel, "binary") != nullptr) ||
				(PyDict_GetItemString(kernel, "cubin") != nullptr);
			PyObject* bc = PyDict_GetItemString(kernel, "boundscheck");
			const bool boundscheck = (bc == nullptr) || PyObject_IsTrue(bc);
			if (!MatchActiveBackend(kernel, "launch"))
				return nullptr;
			if (compiled && (!JitKernel(kernel, boundscheck, "launch") || !LinkKernel(kernel, "launch")))
				return nullptr;
		}
	}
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
	void* const stream = (void*)(intptr_t)fixed[7];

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
	hybpy::Backend& backend = hybpy::ActiveBackend();
	hybpy::Module* hmodule = nullptr;
	hybpy::Kernel* hKernel = nullptr;
	hybpy::Status status;

	try
	{
	// prepare parameters. Whatever it still holds on an early return is
	// released when this block is left.
	Marshaller marshaller(backend);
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

	// Every array is known now, so each merged range can be mapped or copied.
	try
	{
		marshaller.FinishArrays();
	}
	HYB_CATCH_ALL("launch (copying arrays to the device)")

	// check if supplemental code is needed
	if (marshaller.functioncudacode.size() != 0)
	{
		// here, we get the cuda code (may think things otherwise with libraries...
		PyObject* kernelcuda = KernelSource(kernel);
		if (kernelcuda == nullptr)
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
			std::string ptxsource, nvrtclog;
			backend.compile(cudasource, headers, KernelDefines(kernel), &ptxsource, &nvrtclog);
			if (ptxsource.size() == 0)
			{
				std::string report("ERROR in JITing code with lambdas :\n");
				report.append(nvrtclog);
				PyErr_SetString(PyExc_RuntimeError, report.c_str());
				return nullptr;
			}

			// link it
			std::string image, infolog, errorlog;
			backend.link(ptxsource, &image, &infolog, &errorlog);
			if (image.empty())
			{
				std::string report("ERROR in module generation :\n");
				report.append(errorlog);

				PyErr_SetString(PyExc_RuntimeError, report.c_str());
				return nullptr;
			}

			// we have our cubin =>  load it
			status = backend.loadModule(image.data(), &hmodule);
			if (!status.ok())
				return SetBackendError("launch: loading the module failed", status);
			if (!StoreCachedModule(kernel, "_lambdamodule", hmodule, nullptr, cudasource))
				return nullptr;
		}
	} else {
		// Any object with a buffer: bytes, which is what ptxlinkcode stores,
		// or the memoryview it used to.
		PyObject* kernelimage = PyDict_GetItemString(kernel, "binary");
		if (kernelimage == nullptr)
			kernelimage = PyDict_GetItemString(kernel, "cubin");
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
			status = backend.loadModule(image.buf, &hmodule);
			PyBuffer_Release(&image);
			if (!status.ok())
				return SetBackendError("launch: loading the module failed", status);
			if (!StoreCachedModule(kernel, "_module", hmodule, kernelimage, std::string()))
				return nullptr;
		}
	}

	{
		std::string kernelname = CUDAKernelWriter::TO_STRING(kernelnameobject);

		status = backend.kernel(hmodule, kernelname.c_str(), &hKernel);
		if (!status.ok())
			return SetBackendError("launch: the kernel is not in its module", status);
	}

	// solve device link table -> a.k.a. .reloc ?
	for (auto iter = marshaller.devicelinktable.begin(); iter != marshaller.devicelinktable.end(); ++iter)
	{
		void* funcptr = nullptr;
		status = backend.functionPointer(hmodule, iter->first.c_str(), &funcptr);
		if (!status.ok())
			return SetBackendError("launch: cannot read a function argument's pointer", status);

		for (size_t k = 0; k < iter->second.size(); ++k)
		{
			*(iter->second[k]) = funcptr;
		}
	}

	// call kernel
	{
		const unsigned grid[3] = { (unsigned)fixed[0], (unsigned)fixed[1], (unsigned)fixed[2] };
		const unsigned block[3] = { (unsigned)fixed[3], (unsigned)fixed[4], (unsigned)fixed[5] };
		status = backend.launch(hKernel, grid, block, (unsigned)fixed[6], stream, &kpaddr[0]);
	}
	if (!status.ok())
		return SetBackendError("launch: the launch was refused", status,
			(status.kind == hybpy::Status::InvalidValue)
				? "check the grid and block dimensions against the device's limits" : nullptr);
	status = backend.synchronize();
	if (!status.ok())
		return SetBackendError("launch: the kernel failed", status,
			(status.kind == hybpy::Status::Trapped)
				? "a thread trapped -- an index outside its array, or a value of the wrong type. "
				  "The GPU context does not survive this: restart the process"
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
			raised = backend.takeRaised(hmodule);
	}

	// arrays="copy": what the kernel wrote comes home, raised or not -- the
	// same partial results a mapped array would be holding.
	try
	{
		marshaller.ReleaseArrays();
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

import hybridizer
import numpy as np
a = np.zeros(5)
hybridizer._hybridizer._inspect(a)

*/
static PyObject* hybridizer_inspect(PyObject* self, PyObject* args)
{
	PyObject* param;
	if (!PyArg_ParseTuple(args, "O", &param))
		return NULL;

	return PyLong_FromLong(42);
}

static PyMethodDef HybridCUDAMethods[] = {
	// ...
	{"version",  hybridizer_version, METH_VARARGS, "Return version."},
	{"processfunction", (PyCFunction)(void(*)(void))hybridizer_processfunction, METH_VARARGS | METH_KEYWORDS,
		"processfunction(function, target=\"cuda\"): transcode a Python function to a kernel."},
	{"processlambda", (PyCFunction)(void(*)(void))hybridizer_processlambda, METH_VARARGS | METH_KEYWORDS,
		"processlambda(function, target=\"cuda\"): transcode a lambda to a device function."},
	{"init", (PyCFunction)(void(*)(void))hybridizer_init, METH_VARARGS | METH_KEYWORDS,
		"init(backend=None, device=None): a context on a device of a backend, the first usable and the one with the most memory unless named; answers the backend's name. Optional." },
	{"devices", hybridizer_devices, METH_NOARGS,
		"devices(): every GPU the usable backends see, as (backend, index, name, memory, arch, in use), "
		"in the order init() tries them." },
	{"backends", hybridizer_backends, METH_NOARGS,
		"backends(): [(name, usable, detail)] for every backend this build has." },
	{"compile", (PyCFunction)(void(*)(void))hybridizer_compile, METH_VARARGS | METH_KEYWORDS,
		"compile(kernel, boundscheck=True): make what processfunction returned ready to launch." },
	{"initcuda", hybridizer_initcuda, METH_VARARGS, "Initialize CUDA context." },
	{"cudajitcode", hybridizer_cudajitcode, METH_VARARGS, "JIT cuda source code." },
	{"ptxlinkcode", hybridizer_ptxlinkcode, METH_VARARGS, "Link ptx code to a module code." },
	{"launch", (PyCFunction)(void(*)(void))hybridizer_launch, METH_VARARGS | METH_KEYWORDS,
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
	{"_disassemble", hybridizer_disassemble, METH_VARARGS, "INTERNAL USE ONLY." },
	{"_inspect", hybridizer_inspect, METH_VARARGS, "INTERNAL USE ONLY." },
	{"_memory_info", hybridizer_memory_info, METH_NOARGS, "INTERNAL USE ONLY: (free, total) device bytes." },

	 // ...
    {NULL, NULL, 0, NULL}        /* Sentinel */
};

// The binary sits inside the hybridizer package, so it is _hybridizer and
// CPython looks for PyInit__hybridizer -- the last dotted component, with the
// package's own name nowhere in it. The package exists because the CUDA DLLs
// have to be findable before this is loaded, which only Python code running
// first can arrange; see hybridizer/__init__.py.
static struct PyModuleDef hybridizermodule = {
	PyModuleDef_HEAD_INIT,
	"hybridizer._hybridizer",   /* name of module */
	NULL, // spam_doc, /* module documentation, may be NULL */
	-1,       /* size of per-interpreter state of the module,
				 or -1 if the module keeps state in global variables. */
	HybridCUDAMethods
};

PyMODINIT_FUNC
PyInit__hybridizer(void)
{
	PyObject *m;

	m = PyModule_Create(&hybridizermodule);
	if (m == NULL)
		return NULL;

	// Left as hybridizer.error: it is the name a user sees in a traceback, and
	// the package re-exports it as hybridizer.error.
	HybridCUDAError = PyErr_NewException("hybridizer.error", NULL, NULL);
	Py_INCREF(HybridCUDAError);
	PyModule_AddObject(m, "error", HybridCUDAError);
	return m;
}

