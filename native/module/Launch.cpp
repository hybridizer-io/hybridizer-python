// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// launch: the arguments marshalled, the kernel run, and what it raised
// raised again in Python.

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
#include "runtime/Marshaller.h"
#include "runtime/ModuleCache.h"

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

PyObject* hybridizer_launch(PyObject* self, PyObject* args, PyObject* kwargs)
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
	// Which way each parameter goes. A dict without it -- a lambda's, one
	// made before the key existed -- goes both ways everywhere, as it did.
	PyObject* directions = PyDict_Check(kernel) ? PyDict_GetItemString(kernel, "argdirections") : nullptr;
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
	if ((directions != nullptr) && (!PyList_Check(directions) || (PyList_GET_SIZE(directions) != nparams)))
		directions = nullptr;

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
	Marshaller marshaller(backend, KernelRealFormat(kernel) == RealFormat::Binary32, &KernelWriter::BuildLambda);
	PyObject* argnames = marshaller.singlePrecision ? PyDict_GetItemString(kernel, "argnames") : nullptr;
	if (argnames && (!PyList_Check(argnames) || PyList_GET_SIZE(argnames) != nparams))
		argnames = nullptr;
	marshaller.copyarrays = copyarrays;

	std::vector<thing> kernelparams((size_t)(nparams > 0 ? nparams : 1));
	std::vector<void*> kpaddr((size_t)(nparams > 0 ? nparams : 1), nullptr);

	for (Py_ssize_t k = 0; k < nparams; ++k)
	{
		try
		{
			PyObject* arg = PyTuple_GET_ITEM(args, firstParamArgID + k);
			if (argnames)
			{
				PyObject* name = PyList_GET_ITEM(argnames, k);
				const char* utf8 = PyUnicode_Check(name) ? PyUnicode_AsUTF8(name) : "?";
				if (!utf8)
					return nullptr;
				marshaller.parameterName = utf8;
			}
			std::string expectedType = KernelWriter::TO_STRING(PyList_GET_ITEM(arglist, k));
			Marshaller::Direction direction = Marshaller::Direction::InOut;
			PyObject* way = (directions != nullptr) ? PyList_GET_ITEM(directions, k) : nullptr;
			if ((way != nullptr) && PyUnicode_Check(way))
			{
				if (PyUnicode_CompareWithASCIIString(way, "in") == 0)
					direction = Marshaller::Direction::In;
				else if (PyUnicode_CompareWithASCIIString(way, "out") == 0)
					direction = Marshaller::Direction::Out;
			}
			kpaddr[(size_t)k] = &kernelparams[(size_t)k];
			marshaller.MarshalParameter(expectedType, direction, arg, (char*)&kernelparams[(size_t)k],
				(int)k + 1);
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
		std::string kernelsourcestring = KernelWriter::TO_STRING(kernelcuda);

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
		// The entry point's own name where the target reserves the Python one
		// (`kernel` on Metal is written __hyb_kernel); kernelname otherwise,
		// and in a dict made before "entrypoint" existed.
		PyObject* entrypoint = PyDict_GetItemString(kernel, "entrypoint");
		std::string kernelname = KernelWriter::TO_STRING(
			((entrypoint != nullptr) && PyUnicode_Check(entrypoint)) ? entrypoint : kernelnameobject);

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
PyObject* hybridizer_inspect(PyObject* self, PyObject* args)
{
	PyObject* param;
	if (!PyArg_ParseTuple(args, "O", &param))
		return NULL;

	return PyLong_FromLong(42);
}

// _transfer_info(): (to the device, back to the host), the bytes of array
// data launch(..., arrays="copy") has copied since the extension was loaded,
// and a device array's own copies: device_array and copy_from one way,
// to_host the other. Internal: what the tests of In and Out and of device
// arrays read, since an array that was not copied can hold the same numbers
// as one that was.
PyObject* hybridizer_transfer_info(PyObject* self, PyObject* args)
{
	return Py_BuildValue("(KK)", (unsigned long long)Marshaller::BytesToDevice(),
		(unsigned long long)Marshaller::BytesToHost());
}
