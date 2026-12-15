// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// device_array(a): an array that stays on the device across launches, and
// device_empty(shape, dtype), the same with nothing copied into it.
//
// Every numpy array launch is given is made visible to the device for that
// launch and released after it, mapped or copied there and back. A kernel run
// many times over the same data pays for that on every launch. A device array
// is allocated in device memory once, filled from `a` once, and handed to
// each launch as it is: the marshaller points the kernel at its memory, with
// no mapping, no copy in and no copy back, in either arrays= mode and whatever
// In or Out says.
//
// It is a snapshot. `a` and the device array are independent from the moment
// it is made -- on Metal too, where the memory is unified and the copy is a
// memcpy: one semantics on every backend was chosen over a zero-copy view on
// one. A view, arrays="map", is refused by name until it exists.
//
// Like a cached module (runtime/ModuleCache.cpp), it belongs to the backend
// and the context it was allocated in, and is refused anywhere else. What a
// second init does to its memory, per backend:
//  - CUDA makes a new context on top of the old one, which is never destroyed:
//    the memory stays valid in the old context and means nothing in the new.
//    The array is refused, and its memory is left to the old context rather
//    than handed to cuMemFree under one that does not own it;
//  - HIP keeps each device's primary context: on the same device the array
//    stays usable; on another it is refused, and usable again once init()
//    comes back to its device;
//  - Metal has one device for the life of the process, and the array is
//    always usable while Metal is the backend in use.
// So free() and the collection of the object release the memory only when its
// context is the current one, and never twice: a freed array holds no address.

#include "runtime/DeviceArray.h"

#include "module/Module.h"
#include "runtime/Marshaller.h"

#include <cstring>
#include <string>
#include <vector>

PyTypeObject DeviceArrayType = { PyVarObject_HEAD_INIT(nullptr, 0) };

std::string DeviceArrayUnusable(const DeviceArrayObject* array)
{
	if (array->cells == 0)
		return "has been freed";
	hybpy::Backend& active = hybpy::ActiveBackend();
	if (array->backend != &active)
		return std::string("was allocated under ") + array->backend->name() +
			", and the backend in use is " + active.name() +
			": a device array is only usable under the backend it was allocated in";
	if (array->backend->contextId() != array->context)
		return std::string("belongs to a ") + array->backend->name() + " context that is no "
			"longer the current one -- init() has made another since, or this is another "
			"thread -- and a device array is only usable in the context it was allocated in; "
			"make it again with device_array()";
	return std::string();
}

// The memory, released if its context is the current one and left to that
// context otherwise (see the top of this file); either way the array holds
// no address afterwards, so nothing is released twice.
static void Release(DeviceArrayObject* array)
{
	if ((array->backend != nullptr) && (array->context != 0) &&
		(array->context == array->backend->contextId()))
	{
		if (array->cells != 0)
			array->backend->release(array->cells);
		if (array->descriptor != 0)
			array->backend->release(array->descriptor);
	}
	array->cells = 0;
	array->descriptor = 0;
}

// A numpy array's cells in C order: its own memory when it is laid out so,
// else a copy gathered through its strides -- a[::2], a column, a[::-1].
struct HostCells
{
	Py_buffer view;
	bool held = false;
	std::vector<char> gathered;
	const void* data = nullptr;
	size_t bytes = 0;

	~HostCells()
	{
		if (held)
			PyBuffer_Release(&view);
	}

	static void Gather(const char* from, int axis, const Py_buffer& v, char*& to)
	{
		for (Py_ssize_t k = 0; k < v.shape[axis]; ++k)
		{
			const char* cell = from + k * v.strides[axis];
			if (axis + 1 == v.ndim)
			{
				::memcpy(to, cell, (size_t)v.itemsize);
				to += v.itemsize;
			}
			else
				Gather(cell, axis + 1, v, to);
		}
	}

	// Throws, with the reason pushed, as MapNumpyArray does for the same
	// arrays: an empty axis, a buffer that does not describe its shape.
	void Read(PyObject* item, int ndim)
	{
		if (PyObject_GetBuffer(item, &view, PyBUF_STRIDES) != 0)
		{
			PyErr_Clear();
			PushError("Could not get a strided buffer for a numpy argument");
			throw 1;
		}
		held = true;
		if (view.itemsize <= 0)
		{
			PushError("A numpy argument's buffer reports no item size");
			throw 1;
		}
		if ((view.ndim != ndim) || (view.shape == nullptr) || (view.strides == nullptr))
		{
			PushError("A numpy argument's buffer does not describe its shape");
			throw 1;
		}
		bool contiguous = true;
		Py_ssize_t stride = view.itemsize;
		for (int k = ndim - 1; k >= 0; --k)
		{
			if (view.shape[k] <= 0)
			{
				PushError("A numpy argument has an empty axis; "
					"there is no memory to copy to the device");
				throw 1;
			}
			if ((view.shape[k] > 1) && (view.strides[k] != stride))
				contiguous = false;
			stride *= view.shape[k];
		}
		bytes = (size_t)stride;
		if (contiguous)
		{
			data = view.buf;
			return;
		}
		gathered.resize(bytes);
		char* to = &gathered[0];
		Gather((const char*)view.buf, 0, view, to);
		data = &gathered[0];
	}
};

static std::string ShapeText(int ndim, const int64_t* shape)
{
	std::string text("(");
	for (int k = 0; k < ndim; ++k)
		text += std::to_string(shape[k]) + ((ndim == 1) ? "," : (k + 1 < ndim) ? ", " : "");
	return text + ")";
}

static const char* DtypeName(int dtype)
{
	const Marshaller::nptyped* typed = Marshaller::TypedArrayOf(dtype, nullptr);
	return (typed != nullptr) ? typed->numpyname : "?";
}

// False, with a RuntimeError saying why, when the array cannot be used now.
static bool Usable(const DeviceArrayObject* array, const char* where)
{
	const std::string why = DeviceArrayUnusable(array);
	if (why.empty())
		return true;
	PyErr_Format(PyExc_RuntimeError, "%s: this device array %s", where, why.c_str());
	return false;
}

// A device array of that shape, its memory and its descriptor allocated and
// the cells left as the allocation gave them; `like` is a numpy array of its
// dtype. nullptr, with the exception set, when the device refuses.
static DeviceArrayObject* NewDeviceArray(const char* where, hybpy::Backend& backend,
	PyObject* like, int ndim, int dtype, size_t itemsize, const int64_t* shape, size_t nbytes)
{
	PyObject* dtypeobject = PyObject_GetAttrString(like, "dtype");
	if (dtypeobject == nullptr)
		return nullptr;
	DeviceArrayObject* array = PyObject_New(DeviceArrayObject, &DeviceArrayType);
	if (array == nullptr)
	{
		Py_DECREF(dtypeobject);
		return nullptr;
	}
	// Complete before anything is allocated, so that dropping it releases
	// whatever was.
	array->backend = &backend;
	array->context = backend.contextId();
	array->device = backend.device();
	array->cells = 0;
	array->descriptor = 0;
	array->ndim = ndim;
	array->dtype = dtype;
	array->itemsize = itemsize;
	array->nbytes = nbytes;
	for (int k = 0; k < 4; ++k)
		array->shape[k] = (k < ndim) ? shape[k] : 0;
	array->dtypeobject = dtypeobject;

	hybpy::Status status = backend.alloc(array->nbytes, &(array->cells));
	if (!status.ok())
	{
		array->cells = 0;
		Py_DECREF(array);
		SetBackendError((std::string(where) + ": could not allocate " + std::to_string(nbytes) +
			" bytes of device memory").c_str(), status);
		return nullptr;
	}

	// The descriptor MapNumpyArray builds for a launch, built once: the data
	// pointer, then a byte stride and a length per axis, C order.
	const size_t arsize = sizeof(void*) + (size_t)ndim * sizeof(Marshaller::npshape);
	std::vector<unsigned char> ar(arsize, 0);
	::memcpy(&(ar[0]), &(array->cells), sizeof(void*));
	int64_t stride = (int64_t)itemsize;
	for (int k = ndim - 1; k >= 0; --k)
	{
		Marshaller::npshape s;
		s.stride = stride;
		s.shape = array->shape[k];
		::memcpy(&(ar[sizeof(void*) + (size_t)k * sizeof(Marshaller::npshape)]), &s, sizeof(s));
		stride *= array->shape[k];
	}
	status = backend.alloc(arsize, &(array->descriptor));
	if (status.ok())
		status = backend.toDevice(array->descriptor, &(ar[0]), arsize);
	else
		array->descriptor = 0;
	if (!status.ok())
	{
		Py_DECREF(array);
		SetBackendError((std::string(where) + ": could not write the array's shape to the device").c_str(),
			status);
		return nullptr;
	}
	return array;
}

PyObject* hybridizer_device_array(PyObject* self, PyObject* args, PyObject* kwargs)
{
	static const char* keywords[] = { "a", "arrays", nullptr };
	PyObject* item = nullptr;
	PyObject* mode = nullptr;
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O:device_array", const_cast<char**>(keywords),
			&item, &mode))
		return nullptr;
	// The keyword launch has, with the one mode that exists here. "map" is
	// what comes next -- device memory that is the host array's own pages --
	// and is refused by name rather than taken as "copy".
	if (mode != nullptr)
	{
		const bool copy = PyUnicode_Check(mode) && (PyUnicode_CompareWithASCIIString(mode, "copy") == 0);
		const bool map = PyUnicode_Check(mode) && (PyUnicode_CompareWithASCIIString(mode, "map") == 0);
		if (map)
		{
			PyErr_SetString(PyExc_ValueError,
				"device_array: arrays=\"map\", a device array that is a view of the host array, "
				"is not available yet; arrays=\"copy\", the default, copies its cells once");
			return nullptr;
		}
		if (!copy)
		{
			PyErr_Format(PyExc_ValueError, "device_array: arrays must be \"copy\", not %R", mode);
			return nullptr;
		}
	}
	if (!Marshaller::IsNumpyArray(item))
	{
		PyErr_Format(PyExc_TypeError, "device_array: a must be a numpy array, not %.100s",
			Py_TYPE(item)->tp_name);
		return nullptr;
	}
	if (!EnsureBackend("device_array"))
		return nullptr;
	hybpy::Backend& backend = hybpy::ActiveBackend();

	try
	{
		int ndim = 0;
		int dtype = 0;
		size_t itemsize = 0;
		Marshaller::NumpyArrayKind(item, &ndim, &dtype, &itemsize);
		HostCells host;
		host.Read(item, ndim);

		int64_t shape[4] = { 0, 0, 0, 0 };
		for (int k = 0; k < ndim; ++k)
			shape[k] = (int64_t)(host.view.shape[k]);
		DeviceArrayObject* array = NewDeviceArray("device_array", backend, item, ndim, dtype,
			itemsize, shape, host.bytes);
		if (array == nullptr)
			return nullptr;

		const hybpy::Status status = backend.toDevice(array->cells, host.data, host.bytes);
		if (!status.ok())
		{
			Py_DECREF(array);
			return SetBackendError("device_array: could not copy the array to the device", status);
		}
		Marshaller::BytesToDevice() += host.bytes;
		return (PyObject*)array;
	}
	HYB_CATCH_ALL("device_array")
}

// device_empty(shape, dtype): a device array as numpy.empty makes a numpy
// array -- the memory, and no copy into it. numpy reads the shape and the
// dtype: a zero-stride view of one cell has both and holds nothing, so the
// host allocates nothing either, and the refusals are device_array's.
PyObject* hybridizer_device_empty(PyObject* self, PyObject* args, PyObject* kwargs)
{
	static const char* keywords[] = { "shape", "dtype", nullptr };
	PyObject* shapearg = nullptr;
	PyObject* dtypearg = Py_None;
	if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O:device_empty", const_cast<char**>(keywords),
			&shapearg, &dtypearg))
		return nullptr;
	if (!EnsureBackend("device_empty"))
		return nullptr;
	hybpy::Backend& backend = hybpy::ActiveBackend();

	PyObject* numpy = PyImport_ImportModule("numpy");
	if (numpy == nullptr)
		return nullptr;
	PyObject* cell = PyObject_CallMethod(numpy, "empty", "(()O)", dtypearg);
	PyObject* like = (cell == nullptr) ? nullptr
		: PyObject_CallMethod(numpy, "broadcast_to", "OO", cell, shapearg);
	Py_XDECREF(cell);
	Py_DECREF(numpy);
	if (like == nullptr)
		return nullptr;

	// Released on every way out, the throwing ones included.
	struct Owned
	{
		PyObject* object;
		~Owned() { Py_DECREF(object); }
	} owned = { like };

	try
	{
		int ndim = 0;
		int dtype = 0;
		size_t itemsize = 0;
		Marshaller::NumpyArrayKind(like, &ndim, &dtype, &itemsize);
		Py_buffer view;
		if (PyObject_GetBuffer(like, &view, PyBUF_STRIDES) != 0)
			return nullptr;
		int64_t shape[4] = { 0, 0, 0, 0 };
		size_t nbytes = itemsize;
		bool empty = false;
		bool toobig = false;
		for (int k = 0; k < ndim; ++k)
		{
			shape[k] = (int64_t)(view.shape[k]);
			if (shape[k] == 0)
				empty = true;
			else if (nbytes > (size_t)PY_SSIZE_T_MAX / (size_t)shape[k])
				toobig = true;
			else
				nbytes *= (size_t)shape[k];
		}
		PyBuffer_Release(&view);
		if (empty)
		{
			PyErr_Format(PyExc_ValueError,
				"device_empty: every axis of shape must have at least one cell, not %s",
				ShapeText(ndim, shape).c_str());
			return nullptr;
		}
		if (toobig)
		{
			PyErr_SetString(PyExc_ValueError, "device_empty: shape is too large");
			return nullptr;
		}
		return (PyObject*)NewDeviceArray("device_empty", backend, like, ndim, dtype, itemsize,
			shape, nbytes);
	}
	HYB_CATCH_ALL("device_empty")
}

static void DeviceArray_dealloc(PyObject* self)
{
	DeviceArrayObject* array = (DeviceArrayObject*)self;
	Release(array);
	Py_XDECREF(array->dtypeobject);
	Py_TYPE(self)->tp_free(self);
}

static PyObject* DeviceArray_shape(PyObject* self, void*)
{
	const DeviceArrayObject* array = (const DeviceArrayObject*)self;
	PyObject* shape = PyTuple_New(array->ndim);
	if (shape == nullptr)
		return nullptr;
	for (int k = 0; k < array->ndim; ++k)
	{
		PyObject* length = PyLong_FromLongLong(array->shape[k]);
		if (length == nullptr)
		{
			Py_DECREF(shape);
			return nullptr;
		}
		PyTuple_SET_ITEM(shape, k, length);
	}
	return shape;
}

static PyObject* DeviceArray_dtype(PyObject* self, void*)
{
	PyObject* dtype = ((DeviceArrayObject*)self)->dtypeobject;
	Py_INCREF(dtype);
	return dtype;
}

static PyObject* DeviceArray_ndim(PyObject* self, void*)
{
	return PyLong_FromLong(((DeviceArrayObject*)self)->ndim);
}

static PyObject* DeviceArray_nbytes(PyObject* self, void*)
{
	return PyLong_FromSize_t(((DeviceArrayObject*)self)->nbytes);
}

static PyObject* DeviceArray_backend(PyObject* self, void*)
{
	return PyUnicode_FromString(((DeviceArrayObject*)self)->backend->name());
}

static PyObject* DeviceArray_device(PyObject* self, void*)
{
	return PyLong_FromLong(((DeviceArrayObject*)self)->device);
}

// to_host(): a new numpy array of the same shape and dtype, holding what the
// device array holds now. numpy makes it -- the extension does not link
// numpy, and asks it the way Python code would.
static PyObject* DeviceArray_to_host(PyObject* self, PyObject*)
{
	DeviceArrayObject* array = (DeviceArrayObject*)self;
	if (!Usable(array, "to_host"))
		return nullptr;
	PyObject* numpy = PyImport_ImportModule("numpy");
	if (numpy == nullptr)
		return nullptr;
	PyObject* shape = DeviceArray_shape(self, nullptr);
	PyObject* out = (shape == nullptr) ? nullptr
		: PyObject_CallMethod(numpy, "empty", "OO", shape, array->dtypeobject);
	Py_XDECREF(shape);
	Py_DECREF(numpy);
	if (out == nullptr)
		return nullptr;
	Py_buffer view;
	if (PyObject_GetBuffer(out, &view, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) != 0)
	{
		Py_DECREF(out);
		return nullptr;
	}
	hybpy::Status status;
	if (view.len == (Py_ssize_t)array->nbytes)
		status = array->backend->toHost(view.buf, array->cells, array->nbytes);
	else
	{
		status.kind = hybpy::Status::Failed;
		status.code = -1;
		status.name = "numpy.empty made an array of another size";
	}
	PyBuffer_Release(&view);
	if (!status.ok())
	{
		Py_DECREF(out);
		return SetBackendError("to_host: could not copy the device array back", status);
	}
	Marshaller::BytesToHost() += array->nbytes;
	return out;
}

// copy_from(a): `a`'s cells copied into the device array, which keeps its
// memory: `a` has its shape and its dtype, and may be laid out any way.
static PyObject* DeviceArray_copy_from(PyObject* self, PyObject* item)
{
	DeviceArrayObject* array = (DeviceArrayObject*)self;
	if (!Usable(array, "copy_from"))
		return nullptr;
	if (!Marshaller::IsNumpyArray(item))
	{
		PyErr_Format(PyExc_TypeError, "copy_from: a must be a numpy array, not %.100s",
			Py_TYPE(item)->tp_name);
		return nullptr;
	}
	try
	{
		int ndim = 0;
		int dtype = 0;
		size_t itemsize = 0;
		Marshaller::NumpyArrayKind(item, &ndim, &dtype, &itemsize);
		HostCells host;
		host.Read(item, ndim);
		bool same = (ndim == array->ndim) && (dtype == array->dtype);
		int64_t shape[4] = { 0, 0, 0, 0 };
		for (int k = 0; k < ndim; ++k)
		{
			shape[k] = (int64_t)(host.view.shape[k]);
			same = same && (shape[k] == array->shape[k]);
		}
		if (!same)
		{
			PyErr_Format(PyExc_ValueError,
				"copy_from: the array is %s of shape %s, and this device array holds %s of shape %s",
				DtypeName(dtype), ShapeText(ndim, shape).c_str(), DtypeName(array->dtype),
				ShapeText(array->ndim, array->shape).c_str());
			return nullptr;
		}
		const hybpy::Status status = array->backend->toDevice(array->cells, host.data, host.bytes);
		if (!status.ok())
			return SetBackendError("copy_from: could not copy the array to the device", status);
		Marshaller::BytesToDevice() += host.bytes;
		Py_RETURN_NONE;
	}
	HYB_CATCH_ALL("copy_from")
}

// free(): the device memory released now rather than when the object is
// collected. Using the array afterwards is refused; freeing it again does
// nothing, as closing a closed file does.
static PyObject* DeviceArray_free(PyObject* self, PyObject*)
{
	Release((DeviceArrayObject*)self);
	Py_RETURN_NONE;
}

static PyObject* DeviceArray_repr(PyObject* self)
{
	const DeviceArrayObject* array = (const DeviceArrayObject*)self;
	return PyUnicode_FromFormat("DeviceArray(shape=%s, dtype=%s, backend='%s'%s)",
		ShapeText(array->ndim, array->shape).c_str(), DtypeName(array->dtype),
		array->backend->name(), (array->cells == 0) ? ", freed" : "");
}

static PyGetSetDef DeviceArrayGetSet[] = {
	{ "shape", DeviceArray_shape, nullptr, "The shape of the array it was made from.", nullptr },
	{ "dtype", DeviceArray_dtype, nullptr, "The numpy dtype of its cells.", nullptr },
	{ "ndim", DeviceArray_ndim, nullptr, "The number of axes.", nullptr },
	{ "nbytes", DeviceArray_nbytes, nullptr, "The bytes it holds on the device.", nullptr },
	{ "backend", DeviceArray_backend, nullptr, "The backend it was allocated under.", nullptr },
	{ "device", DeviceArray_device, nullptr, "The index of the device it was allocated on.", nullptr },
	{ nullptr, nullptr, nullptr, nullptr, nullptr },
};

static PyMethodDef DeviceArrayMethods[] = {
	{ "to_host", DeviceArray_to_host, METH_NOARGS,
		"to_host(): a new numpy array with what the device array holds now." },
	{ "copy_from", DeviceArray_copy_from, METH_O,
		"copy_from(a): copy a numpy array of the same shape and dtype into the device array." },
	{ "free", DeviceArray_free, METH_NOARGS,
		"free(): release the device memory now; the array cannot be used afterwards." },
	{ nullptr, nullptr, 0, nullptr },
};

bool AddDeviceArrayType(PyObject* module)
{
	DeviceArrayType.tp_name = "hybridizer.DeviceArray";
	DeviceArrayType.tp_basicsize = sizeof(DeviceArrayObject);
	DeviceArrayType.tp_dealloc = DeviceArray_dealloc;
	DeviceArrayType.tp_repr = DeviceArray_repr;
	DeviceArrayType.tp_flags = Py_TPFLAGS_DEFAULT;
	DeviceArrayType.tp_doc =
		"An array in device memory, kept across launches: made by device_array(a) or "
		"device_empty(shape, dtype), passed to launch like a numpy array, read back with to_host().";
	DeviceArrayType.tp_methods = DeviceArrayMethods;
	DeviceArrayType.tp_getset = DeviceArrayGetSet;
	// No tp_new: device_array() and device_empty() are the ways to make one.
	if (PyType_Ready(&DeviceArrayType) != 0)
		return false;
	Py_INCREF(&DeviceArrayType);
	if (PyModule_AddObject(module, "DeviceArray", (PyObject*)&DeviceArrayType) != 0)
	{
		Py_DECREF(&DeviceArrayType);
		return false;
	}
	return true;
}
