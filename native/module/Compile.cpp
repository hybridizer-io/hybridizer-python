// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// processfunction and compile: a Python function to GPU source, the source
// to an image, the image to a loaded module.

#include "core/Python.h"

#include "transcoder/KernelWriter.h"
#include "transcoder/Transcoder.h"

#include "core/Errors.h"

#include "runtime/Backend.h"

// The marshaller assembles a variable-rank numpyndarray as bytes.
#include <algorithm>
#include <climits>
#include <cstring>
#include <vector>

#include "module/Module.h"

// The backend a `target` keyword names, whose dialect the transcoder writes;
// when there is none, the backend in use, choosing one as init() would if
// none has been -- and CUDA when no backend can be initialised, since
// transcoding needs no GPU. A backend answers for its dialects even where it
// cannot run. Null, with the Python exception set, for a name this build
// does not know: refused here, before anything is transcoded, rather than as
// a compile error later.
static hybpy::Backend* BackendArgument(PyObject* target)
{
	if (target == nullptr || target == Py_None)
	{
		if (!EnsureBackend("processfunction"))
			PyErr_Clear();
		return &hybpy::ActiveBackend();
	}
	if (!PyUnicode_Check(target))
	{
		PyErr_SetString(PyExc_TypeError, "target must be a str, such as \"cuda\"");
		return nullptr;
	}
	const char* name = PyUnicode_AsUTF8(target);
	if (name == nullptr)
		return nullptr;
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
	return backend;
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
		PyObject* kernel = KernelWriter::BuildModule(method, dialect);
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

static std::string ModuleDirectory();

// How far up the stack a warning is attributed: past the hybridizer package's
// own frames (_dispatch, _interpreter), whichever path led here, to the line
// that called it -- where the warnings module shows it, and once per line.
static int CallerStackLevel()
{
	const std::string package = ModuleDirectory();
	int level = 1;
	if (package.empty())
		return level;
	PyObject* frame = (PyObject*)PyEval_GetFrame();
	Py_XINCREF(frame);
	while ((frame != nullptr) && (frame != Py_None))
	{
		PyObject* code = PyObject_GetAttrString(frame, "f_code");
		PyObject* file = (code != nullptr) ? PyObject_GetAttrString(code, "co_filename") : nullptr;
		Py_XDECREF(code);
		const char* path = ((file != nullptr) && PyUnicode_Check(file)) ? PyUnicode_AsUTF8(file) : nullptr;
		const bool inside = (path != nullptr) &&
			(::strncmp(path, package.c_str(), package.size()) == 0) &&
			((path[package.size()] == '/') || (path[package.size()] == '\\'));
		Py_XDECREF(file);
		if (!inside)
			break;
		++level;
		PyObject* back = PyObject_GetAttrString(frame, "f_back");
		Py_DECREF(frame);
		frame = back;
	}
	Py_XDECREF(frame);
	PyErr_Clear();   // a frame that could not be read ends the walk, nothing more
	return level;
}

// A kernel asked for in single precision, run in double by `backend`, which
// does not implement single precision yet. False with the warning raised,
// when a filter made it an error: nothing may have been changed before.
bool WarnSinglePrecision(const char* where, const char* backend)
{
	return PyErr_WarnFormat(PrecisionWarning, CallerStackLevel(),
		"%s: single precision is not supported yet on the %s backend; the kernel runs in double precision",
		where, backend) == 0;
}

// _warn_precision(where, backend): the same warning, for the python backend.
PyObject* hybridizer_warn_precision(PyObject* self, PyObject* args)
{
	const char* where;
	const char* backend;
	if (!PyArg_ParseTuple(args, "ss:_warn_precision", &where, &backend))
		return nullptr;
	if (!WarnSinglePrecision(where, backend))
		return nullptr;
	Py_RETURN_NONE;
}

// `backend`'s dialect for `real`, asked of the backend, which alone knows
// which formats it implements; binary64, its default, with a
// PrecisionWarning, where it does not implement `real`. Null with the
// warning raised, when a filter made it an error.
static const TargetDialect* DialectOrDouble(hybpy::Backend& backend, RealFormat real, const char* where)
{
	const TargetDialect* dialect = backend.dialectFor(real);
	if (dialect != nullptr)
		return dialect;
	if (!WarnSinglePrecision(where, backend.name()))
		return nullptr;
	return backend.dialect();
}

// processfunction(function, target=None, precision=None): for the backend in
// use, or `target`'s. precision "double" is what every backend does; "single"
// is what the backend implements of it -- Metal alone so far -- and elsewhere
// a PrecisionWarning, then double.
PyObject* hybridizer_processfunction(PyObject* self, PyObject* args, PyObject* kwargs)
{
	static const char* keywords[] = { "function", "target", "precision", nullptr };
	PyObject* method;
	PyObject* target = nullptr;
	PyObject* precision = Py_None;
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|OO:processfunction",
			const_cast<char**>(keywords), &method, &target, &precision))
		return nullptr;
	hybpy::Backend* backend = BackendArgument(target);
	if (backend == nullptr)
		return nullptr;
	const TargetDialect* dialect = backend->dialect();
	if (precision != Py_None)
	{
		if (!PyUnicode_Check(precision))
		{
			PyErr_SetString(PyExc_TypeError, "precision must be 'single', 'double', or None");
			return nullptr;
		}
		const bool single = (PyUnicode_CompareWithASCIIString(precision, "single") == 0);
		if (!single && (PyUnicode_CompareWithASCIIString(precision, "double") != 0))
		{
			PyErr_SetString(PyExc_ValueError, "precision must be 'single', 'double', or None");
			return nullptr;
		}
		dialect = DialectOrDouble(*backend, single ? RealFormat::Binary32 : RealFormat::Binary64,
			"processfunction");
		if (dialect == nullptr)
			return nullptr;
	}
	return Transcode(method, dialect, "processfunction");
}

// The kernel's target name, or null for a kernel that does not say.
const char* KernelTarget(PyObject* kernel)
{
	PyObject* target = PyDict_GetItemString(kernel, "target");
	return ((target != nullptr) && PyUnicode_Check(target)) ? PyUnicode_AsUTF8(target) : nullptr;
}

// The format the kernel was transcoded for: its "precision", which
// processfunction writes only for binary32.
RealFormat KernelRealFormat(PyObject* kernel)
{
	PyObject* precision = PyDict_GetItemString(kernel, "precision");
	return ((precision != nullptr) && PyUnicode_Check(precision) &&
		(PyUnicode_CompareWithASCIIString(precision, "single") == 0))
		? RealFormat::Binary32 : RealFormat::Binary64;
}

// A kernel transcoded for another backend than the one in use, transcoded
// again for it, in place, from the function processfunction kept: the dict
// is emptied and refilled, so what it held for the other backend goes. False
// with a Python error set; a kernel with no function to transcode from is
// refused, by its target's name. It keeps its format where the backend in
// use implements it; a kernel transcoded in single precision for Metal goes
// to a backend that does not in double, with a PrecisionWarning.
bool MatchActiveBackend(PyObject* kernel, const char* where)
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
	// Held from here: the dict that holds it is about to be emptied, and a
	// warning can run any Python code, which may change the dict first. The
	// warning comes before anything is changed, so that one made an error
	// leaves the kernel as it was.
	Py_INCREF(function);
	const TargetDialect* dialect = DialectOrDouble(backend, KernelRealFormat(kernel), where);
	if (dialect == nullptr)
	{
		Py_DECREF(function);
		return false;
	}
	PyObject* fresh = Transcode(function, dialect, where);
	Py_DECREF(function);
	if (fresh == nullptr)
		return false;
	PyDict_Clear(kernel);
	const bool ok = (PyDict_Update(kernel, fresh) == 0);
	Py_DECREF(fresh);
	return ok;
}

// processlambda(function, target="cuda")
PyObject* hybridizer_processlambda(PyObject* self, PyObject* args, PyObject* kwargs)
{
	static const char* keywords[] = { "function", "target", nullptr };
	PyObject* method;
	PyObject* target = nullptr;
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O:processlambda",
			const_cast<char**>(keywords), &method, &target))
		return nullptr;
	hybpy::Backend* backend = BackendArgument(target);
	if (backend == nullptr)
		return nullptr;

	try
	{
		KernelGlobalsScope scope(method);
		PyObject* result = KernelWriter::BuildLambda(method, backend->dialect());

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

PyObject* hybridizer_disassemble(PyObject* self, PyObject* args)
{
	PyObject* method;
	if (!PyArg_ParseTuple(args, "O", &method))
		return nullptr;

	try
	{
		PyObject* result = KernelWriter::Disassemble(method);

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

	PushError(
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
			PushError(
			    std::string("could not read ") + name + " beside hybpython.cuh, in " + dir);
			throw HybridPythonResult::NOT_IMPLEMENTED;
		}
		headers[name] = contents;
	}
	return headers;
}

// Whether this kernel is compiled with the runtime's bounds check. It is,
// unless cudajitcode was told otherwise and wrote False in the dict.
bool KernelChecksBounds(PyObject* kernel)
{
	PyObject* flag = PyDict_GetItemString(kernel, "boundscheck");
	return (flag == nullptr) || (PyObject_IsTrue(flag) != 0);
}

// The macros that choice turns into, for NVRTC.
std::vector<std::string> KernelDefines(PyObject* kernel)
{
	std::vector<std::string> defines;
	if (!KernelChecksBounds(kernel))
		defines.push_back("HYBPYTHON_NO_BOUNDSCHECK");
	return defines;
}

// The kernel's generated source: "source", or "cuda", which is what it was
// called before there was more than one target.
PyObject* KernelSource(PyObject* kernel)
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
bool JitKernel(PyObject* kernel, bool boundscheck, const char* where, bool autoBackend)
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

	const std::string source = KernelWriter::TO_STRING(sourceString);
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
bool LinkKernel(PyObject* kernel, const char* where)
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
		: KernelWriter::TO_STRING(intermediateObject);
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
PyObject* hybridizer_cudajitcode(PyObject* self, PyObject* args)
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
PyObject* hybridizer_ptxlinkcode(PyObject* self, PyObject* args)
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
PyObject* hybridizer_compile(PyObject* self, PyObject* args, PyObject* kwargs)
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
