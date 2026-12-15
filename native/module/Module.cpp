// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
// LINKING ISSUE !! 
// >>> import hybridizer
// Fatal Python error : PyThreadState_Get: no current thread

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

PyObject* HybridCUDAError;
PyObject* PrecisionWarning;

// Every entry point caught `HybridPythonResult` only, but ThrowNotImplemented
// throws `new PythonException(...)` -- a pointer nothing caught, so any
// unsupported construct ended the interpreter with std::terminate instead of
// raising. These helpers turn whatever escapes into a Python exception and
// attach the breadcrumbs the error stack (core/Errors.h) collected on the way up.
//
// Directive: a CPython extension must not let an exception cross the module
// boundary. If you add an entry point, give it the same three catch clauses.
// For the call sites that already formatted their own message.
PyObject* SetHybridErrorRaw(const std::string& message_in)
{
	std::string message(message_in);

	const std::string trace = DrainErrorStack();
	if (!trace.empty())
	{
		message += "\n  at: ";
		message += trace;
	}

	PyErr_SetString(PyExc_RuntimeError, message.c_str());
	return nullptr;
}

PyObject* SetHybridError(const char* where, const std::string& detail)
{
	std::string message(where);
	message += ": ";
	message += detail.empty() ? "no detail" : detail;

	const std::string trace = DrainErrorStack();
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
bool SetDictString(PyObject* dict, const char* key, const std::string& value)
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
PyObject* SetBackendError(const char* what, const hybpy::Status& status,
	const char* hint)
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
// (runtime/BackendRegistry.cpp). Null, with a Python error saying why each candidate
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
bool EnsureBackend(const char* where)
{
	return hybpy::HasActiveBackend() || (InitBackend(nullptr, -1, where) != nullptr);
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
	hybpy::Backend& cuda = *hybpy::BackendNamed("cuda");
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

static PyMethodDef HybridizerMethods[] = {
	// ...
	{"version",  hybridizer_version, METH_VARARGS, "Return version."},
	{"processfunction", (PyCFunction)(void(*)(void))hybridizer_processfunction, METH_VARARGS | METH_KEYWORDS,
		"processfunction(function, target=None, precision=None): transcode a Python function to a kernel. "
		"precision is 'double' (the default, on every backend) or 'single', which Metal implements; "
		"elsewhere 'single' warns with hybridizer.PrecisionWarning and the kernel runs in double precision."},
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
		"	or \"copy\" to copy them there and back; a read-only array or an In parameter \n"
		"	is not copied back, and an Out parameter is not copied there. \n"
		"	A device array (see device_array) is neither: the kernel works in its memory"
		""},
	{"device_array", (PyCFunction)(void(*)(void))hybridizer_device_array, METH_VARARGS | METH_KEYWORDS,
		"device_array(a, arrays=\"copy\"): a numpy array's cells copied once to device memory, "
		"where they stay across launches; launch takes it where it takes a numpy array, and moves "
		"nothing. to_host() reads it back, copy_from(a) writes it again, free() releases it." },
	{"device_empty", (PyCFunction)(void(*)(void))hybridizer_device_empty, METH_VARARGS | METH_KEYWORDS,
		"device_empty(shape, dtype=float): a device array of that shape and dtype with nothing "
		"copied into it; its contents are undefined until a kernel or copy_from writes them." },
	{"_disassemble", hybridizer_disassemble, METH_VARARGS, "INTERNAL USE ONLY." },
	{"_inspect", hybridizer_inspect, METH_VARARGS, "INTERNAL USE ONLY." },
	{"_memory_info", hybridizer_memory_info, METH_NOARGS, "INTERNAL USE ONLY: (free, total) device bytes." },
	{"_warn_precision", hybridizer_warn_precision, METH_VARARGS,
		"INTERNAL USE ONLY: _warn_precision(where, backend), the PrecisionWarning the python backend gives." },
	{"_transfer_info", hybridizer_transfer_info, METH_NOARGS,
		"INTERNAL USE ONLY: (to the device, back to the host) array bytes copied by arrays=\"copy\" "
		"and by device arrays." },

	 // ...
    {NULL, NULL, 0, NULL}        /* Sentinel */
};

// The binary sits inside the hybridizer package, so it is _hybridizer and
// CPython looks for PyInit__hybridizer -- the last dotted component, with the
// package's own name nowhere in it. The package exists because the CUDA DLLs
// have to be findable before this is loaded, which only Python code running
// first can arrange; see src/hybridizer/__init__.py.
static struct PyModuleDef hybridizermodule = {
	PyModuleDef_HEAD_INIT,
	"hybridizer._hybridizer",   /* name of module */
	NULL, // spam_doc, /* module documentation, may be NULL */
	-1,       /* size of per-interpreter state of the module,
				 or -1 if the module keeps state in global variables. */
	HybridizerMethods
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
	// Public, and re-exported by the package as hybridizer.PrecisionWarning,
	// so that a program can filter it or make it an error.
	PrecisionWarning = PyErr_NewExceptionWithDoc("hybridizer.PrecisionWarning",
		"Warned when a kernel asked for in single precision (processfunction(..., precision='single')) "
		"runs in double precision instead, because the backend does not implement single precision "
		"yet: CUDA, HIP and the python backend. A UserWarning, so the warnings module filters it or "
		"turns it into an error.",
		PyExc_UserWarning, NULL);
	if ((PrecisionWarning == NULL) || (PyModule_AddObject(m, "PrecisionWarning", PrecisionWarning) != 0))
	{
		Py_DECREF(m);
		return NULL;
	}
	Py_INCREF(PrecisionWarning);   // kept: PyModule_AddObject took the reference it was given
	// What device_array() makes, public so that isinstance can name it.
	if (!AddDeviceArrayType(m))
	{
		Py_DECREF(m);
		return NULL;
	}
	return m;
}
