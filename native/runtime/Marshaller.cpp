// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// The marshaller's member functions; the struct, its fields and what each
// is for are in Marshaller.h.

#include "runtime/Marshaller.h"

// A lambda handed to a kernel is transcoded when it is marshalled
// (transcodeLambda), and TargetDialect says for which target.
#include "core/TargetDialect.h"

// An array kept on the device by device_array(), handed over as it is.
#include "runtime/DeviceArray.h"

// A Python str as UTF-8, or a marshalling error: the lambda dict's strings.
static std::string Utf8String(PyObject* str)
{
	Py_ssize_t size = 0;
	const char* utf8 = ((str != nullptr) && PyUnicode_Check(str)) ? PyUnicode_AsUTF8AndSize(str, &size) : nullptr;
	if (utf8 == nullptr)
	{
		PyErr_Clear();
		throw HybridPythonResult::INTERNAL_ERROR_PROCESSING_LAMBDA;
	}
	return std::string(utf8, (size_t)size);
}

// The tag of a numpy array's thing: its rank in the low bits, which is how
// the device side tells a one-axis array from a two-axis one, and its dtype
// in the next eight, which is how it tells a float32 cell from a float64 one.
static pytype NumpyTag(int ndim, int dtype)
{
	return (pytype)(pytype::py_numpyndarray_base |
		((dtype << (int)(pytype::py_numpyndarray_dtypeshift)) & pytype::py_numpyndarray_dtypemask) |
		(ndim & pytype::py_numpyndarray_dimmask));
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

const Marshaller::npformat* Marshaller::NumpyFormats(int* count)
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

const Marshaller::nptyped* Marshaller::TypedArrayOf(int dtype, const std::string* celltype)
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

Marshaller::~Marshaller()
{
	for (auto iter = mappeddata.begin(); iter != mappeddata.end(); ++iter)
		for (size_t k = 0; k < iter->second.size(); ++k)
			backend.unmapHost(iter->second[k]);
	for (auto iter = hostgarbage.begin(); iter != hostgarbage.end(); ++iter)
		for (size_t k = 0; k < iter->second.size(); ++k)
			::free(iter->second[k]);
	for (auto iter = devicegarbage.begin(); iter != devicegarbage.end(); ++iter)
		for (size_t k = 0; k < iter->second.size(); ++k)
			backend.release(iter->second[k]);
	// Without the copy back: this is the launch that did not finish.
	for (size_t k = 0; k < arrayregions.size(); ++k)
	{
		if (arrayregions[k].mapped)
			backend.unmapHost(arrayregions[k].low);
		else
			backend.release(arrayregions[k].device);
	}
}

void Marshaller::FinishArrays()
{
	if (pendingarrays.empty())
		return;

	std::vector<size_t> order(pendingarrays.size());
	for (size_t k = 0; k < order.size(); ++k)
		order[k] = k;
	std::sort(order.begin(), order.end(), [this](size_t a, size_t b)
		{ return pendingarrays[a].low < pendingarrays[b].low; });

	// Copied, ranges that overlap become one; ranges that only touch stay
	// two: they share no cell, and merging them would make one allocation
	// of what the caller passed as separate arrays. Mapped, ranges that
	// share a page become one as well.
	std::vector<size_t> regionof(pendingarrays.size(), 0);
	for (size_t k = 0; k < order.size(); ++k)
	{
		const PendingArray& p = pendingarrays[order[k]];
		if (!arrayregions.empty())
		{
			ArrayRegion& last = arrayregions.back();
			const bool joins = copyarrays
				? (p.low < last.low + last.span)
				: (PageOf(p.low) <= PageOf(last.low + last.span - 1));
			if (joins)
			{
				const size_t end = (size_t)(p.low - last.low) + p.span;
				if (end > last.span)
					last.span = end;
				last.upload = last.upload || p.upload || !p.dense;
				last.writeback = last.writeback || p.writeback;
				regionof[order[k]] = arrayregions.size() - 1;
				continue;
			}
		}
		ArrayRegion region;
		region.low = p.low;
		region.span = p.span;
		region.device = 0;
		region.upload = p.upload || !p.dense;
		region.writeback = p.writeback;
		region.mapped = false;
		arrayregions.push_back(region);
		regionof[order[k]] = arrayregions.size() - 1;
	}

	for (size_t k = 0; k < arrayregions.size(); ++k)
	{
		ArrayRegion& region = arrayregions[k];
		if (!copyarrays)
		{
			region.device = backend.mapHost(region.low, region.span);
			if (region.device == 0)
			{
				PushError("Could not page-lock a numpy argument's memory");
				throw 1;
			}
			region.mapped = true;
			continue;
		}
		if (!backend.alloc(region.span, &(region.device)).ok())
		{
			region.device = 0;
			PushError("Could not allocate " + std::to_string(region.span) +
				" bytes of device memory for a numpy argument; arrays=\"map\" needs none");
			throw 1;
		}
		if (!region.upload)
			continue;
		if (!backend.toDevice(region.device, region.low, region.span).ok())
		{
			PushError("Could not copy a numpy argument to the device");
			throw 1;
		}
		BytesToDevice() += region.span;
	}

	for (size_t k = 0; k < pendingarrays.size(); ++k)
	{
		const PendingArray& p = pendingarrays[k];
		const ArrayRegion& region = arrayregions[regionof[k]];
		// The descriptor begins with the data pointer, which is the
		// device address matching buf -- inside the range, not at its
		// start, for a view with a negative stride.
		const hybpy::devptr cells = region.device + (hybpy::devptr)(p.low - region.low) -
			(hybpy::devptr)p.minoff;
		if (!backend.toDevice(p.descriptor, &cells, sizeof(void*)).ok())
		{
			PushError("Could not copy a numpy argument's shape to the device");
			throw 1;
		}
	}
	pendingarrays.clear();
}

void Marshaller::ReleaseArrays()
{
	bool failed = false;
	for (size_t k = 0; k < arrayregions.size(); ++k)
	{
		const ArrayRegion& region = arrayregions[k];
		if (region.mapped)
		{
			backend.unmapHost(region.low);
			continue;
		}
		if (region.writeback)
		{
			if (backend.toHost(region.low, region.device, region.span).ok())
				BytesToHost() += region.span;
			else
				failed = true;
		}
		backend.release(region.device);
	}
	arrayregions.clear();
	if (failed)
	{
		PushError("Could not copy a numpy argument back from the device");
		throw 1;
	}
}

void Marshaller::FreeGarbage(PyObject* item)
{
	for (auto iter = mappeddata[item].begin(); iter != mappeddata[item].end(); ++iter)
	{
		backend.unmapHost(*iter);
	}
	mappeddata.erase(item);
	for (auto iter = hostgarbage[item].begin(); iter != hostgarbage[item].end(); ++iter)
	{
		::free(*iter);
	}
	hostgarbage.erase(item);
	for (auto iter = devicegarbage[item].begin(); iter != devicegarbage[item].end(); ++iter)
	{
		backend.release(*iter);
	}
	devicegarbage.erase(item);
}

bool Marshaller::IsNumpyArray(PyObject* item)
{
	return IsInstanceNamed(item, "numpy.ndarray");
}

void Marshaller::NumpyArrayKind(PyObject* item, int* ndim_out, int* dtype_out, size_t* itemsize_out)
{
	int ndim = 0;
	{
		PyObject* nd = PyObject_GetAttrString(item, "ndim");
		if ((nd == nullptr) || !PyLong_Check(nd))
		{
			Py_XDECREF(nd);
			PyErr_Clear();
			PushError("A numpy argument has no usable ndim");
			throw 1;
		}
		ndim = (int)PyLong_AsLong(nd);
		Py_DECREF(nd);
	}
	if ((ndim < 1) || (ndim > MAX_NUMPY_DIM))
	{
		PushError("A numpy argument has an unsupported number of axes");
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
			PushError("A numpy argument has no usable dtype");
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
			PushError("A numpy argument is not in native byte order; "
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
			PushError("A numpy argument's dtype does not describe itself");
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
			PushError("A numpy argument has a dtype no kernel can hold: '" +
				shown + "'");
			throw 1;
		}
		*dtype_out = dtype;
		*itemsize_out = itemsize;
	}
}

void Marshaller::CheckArrayPrecision(int dtype) const
{
	if (singlePrecision && dtype == np_float64)
	{
		PushError(std::string("Parameter '") + parameterName +
			"' contains a float64 array. Metal single precision requires float32 floating-point arrays; "
			"convert the array with astype(numpy.float32) before launch or device_array.");
		throw 1;
	}
}

void* Marshaller::MapNumpyArray(PyObject* item, int* ndim_out, int* dtype_out)
{
	// The rank is read before the cache is consulted, so that a cache hit
	// still reports it -- the caller needs it for the type tag, which is
	// where the device side learns how many axes to expect.
	//
	// The dtype is read here for the same reason, from the array's own
	// descriptor rather than from the buffer, because the buffer is only
	// fetched on a miss.
	size_t itemsize = 0;
	NumpyArrayKind(item, ndim_out, dtype_out, &itemsize);
	CheckArrayPrecision(*dtype_out);
	const int ndim = *ndim_out;

	// The same array passed again -- the same object, which is one range --
	// adds the way this argument goes to the ways it already went.
	auto found = ghosts.find(item);
	if (found != ghosts.end())
	{
		for (PendingArray& p : pendingarrays)
			if (p.descriptor == (*found).second)
			{
				p.upload = p.upload || (direction != Direction::Out);
				p.writeback = p.writeback || (!p.readonly && (direction != Direction::In));
			}
		return (void*)(uintptr_t)((*found).second);
	}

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
		PushError("Could not get a strided buffer for a numpy argument");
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
		PushError("A numpy argument's buffer reports no item size");
		throw 1;
	}
	if ((data->ndim != ndim) || (data->shape == nullptr) || (data->strides == nullptr))
	{
		PushError("A numpy argument's buffer does not describe its shape");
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
	size_t cells = 1;
	for (int k = 0; k < ndim; ++k)
	{
		if (data->shape[k] <= 0)
		{
			PushError("A numpy argument has an empty axis; "
				"there is no memory to map");
			throw 1;
		}
		cells *= (size_t)(data->shape[k]);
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

	// The data pointer is left null here: FinishArrays fills it in once it
	// knows which arrays share memory, with the device address matching
	// buf -- which for a reversed view sits inside its range rather than
	// at its start.
	char* mapped = nullptr;
	::memcpy(&(ar[0]), &mapped, sizeof(void*));
	for (int k = 0; k < ndim; ++k)
	{
		npshape s;
		s.stride = (int64_t)(data->strides[k]);
		s.shape = (int64_t)(data->shape[k]);
		::memcpy(&(ar[sizeof(void*) + (size_t)k * sizeof(npshape)]), &s, sizeof(npshape));
	}

	hybpy::devptr d_ar;
	if (!backend.alloc(arsize, &d_ar).ok())
	{
		PushError("Could not allocate device memory for a numpy argument's shape");
		throw 1;
	}
	// no host garbage as we do ZeroCopy.
	devicegarbage[item].push_back(d_ar);
	if (!backend.toDevice(d_ar, &(ar[0]), arsize).ok())
	{
		PushError("Could not copy a numpy argument's shape to the device");
		throw 1;
	}

	PendingArray pending;
	pending.descriptor = d_ar;
	pending.low = low;
	pending.span = span;
	pending.minoff = minoff;
	pending.readonly = (data->readonly != 0);
	pending.dense = (cells * (size_t)(data->itemsize) == span);
	pending.upload = (direction != Direction::Out);
	pending.writeback = !pending.readonly && (direction != Direction::In);
	pendingarrays.push_back(pending);

	ghosts[item] = d_ar;
	return (void*)(uintptr_t)d_ar;
}

void Marshaller::UnMapList(PyObject* item)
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
			if (PyList_SetItem(item, k, PyFloat_FromDouble(singlePrecision ? data[k]._single : data[k]._double)) != 0)
				throw HybridPythonResult::MARSHALLING_ERROR;
			break;
		case pytype::py_complex:
			if (PyList_SetItem(item, k, PyComplex_FromDoubles(
				singlePrecision ? data[k]._singleReIm[0] : data[k]._reim[0],
				singlePrecision ? data[k]._singleReIm[1] : data[k]._reim[1])) != 0)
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

// What a sequence holds is marshalled going the sequence's way when that is
// In, and both ways otherwise; see Marshaller::direction. Restored on the
// way out, since a sequence is marshalled in the middle of its parent's
// items.
struct NestedDirection
{
	Marshaller::Direction& direction;
	const Marshaller::Direction saved;
	explicit NestedDirection(Marshaller::Direction& d)
		: direction(d), saved(d)
	{
		if (d != Marshaller::Direction::In)
			d = Marshaller::Direction::InOut;
	}
	~NestedDirection() { direction = saved; }
};

void* Marshaller::MapList(PyObject* item) // -- static mapping... => cannot modify list length
{
	// Read back unless every argument it is passed as is In.
	const bool back = (direction != Direction::In);
	auto found = ghosts.find(item);
	if (found != ghosts.end())
	{
		listreadback[item] = listreadback[item] || back;
		return (void*)(uintptr_t)((*found).second);
	}

	if (!PyList_Check(item))
		throw HybridPythonResult::INVALID_ARGUMENT;
	listreadback[item] = back;
	NestedDirection nested(direction);

	hybpy::devptr d_ar;
	if (!backend.alloc(sizeof(pylist), &d_ar).ok())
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
	res.data = (thing*)(uintptr_t)backend.mapHost(data, (size_t)(len > 0 ? len : 1) * sizeof(thing));
	if (res.data == nullptr)
	{
		PushError("Could not page-lock a list or tuple argument's memory");
		throw 1;
	}
	mappeddata[item].push_back(data);

	if (!backend.toDevice(d_ar, &res, 2 * sizeof(int64_t)).ok())
		throw HybridPythonResult::MARSHALLING_ERROR;

	return (void*)(uintptr_t)d_ar;
}

void Marshaller::UnMapTuple(PyObject* item)
{
	// well tuples seem immutable...
}

void* Marshaller::MapTuple(PyObject* item)
{
	auto found = ghosts.find(item);
	if (found != ghosts.end())
		return (void*)(uintptr_t)((*found).second);

	if (!PyTuple_Check(item))
		throw HybridPythonResult::INVALID_ARGUMENT;
	NestedDirection nested(direction);

	hybpy::devptr d_ar;
	if (!backend.alloc(sizeof(pylist), &d_ar).ok())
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
	res.data = (thing*)(uintptr_t)backend.mapHost(data, (size_t)(len > 0 ? len : 1) * sizeof(thing));
	if (res.data == nullptr)
	{
		PushError("Could not page-lock a list or tuple argument's memory");
		throw 1;
	}
	mappeddata[item].push_back(data);

	if (!backend.toDevice(d_ar, &res, 2 * sizeof(int64_t)).ok())
		throw HybridPythonResult::MARSHALLING_ERROR;

	return (void*)(uintptr_t)d_ar;
}

bool Marshaller::LambdaTranscodedFor(PyObject* item, const TargetDialect* dialect)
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

std::string Marshaller::GetFunctionOrLambdaDeviceName(PyObject* item)
{
	if (!LambdaTranscodedFor(item, backend.dialect()))
	{
		transcodeLambda(item, backend.dialect());
	}
	PyObject* hybridizerdict = PyObject_GetAttrString(item, "__hybrid_cuda__");
	if (hybridizerdict == nullptr)
		throw HybridPythonResult::INTERNAL_ERROR_PROCESSING_LAMBDA;
	// The lambda's generated source, under "source" ("cuda" before there
	// was another target).
	PyObject* source = PyDict_GetItemString(hybridizerdict, "source");
	if ((source == nullptr) || !PyUnicode_Check(source))
		source = PyDict_GetItemString(hybridizerdict, "cuda");
	if ((source == nullptr) || !PyUnicode_Check(source))
		throw HybridPythonResult::INTERNAL_ERROR_PROCESSING_LAMBDA;
	functioncudacode[item] = Utf8String(source);
	
	PyObject* lambdapointername = PyDict_GetItemString(hybridizerdict, "lambdapointername");
	if (lambdapointername == nullptr)
	{
		throw HybridPythonResult::CANNOT_FIND_LAMBDA_POINTER_NAME;
	}
	return Utf8String(lambdapointername);
}

void Marshaller::MarshalParameter(const std::string& expectedType, Direction parameterdirection,
	PyObject* item, char* current, int position)
{
	if (parameterdirection == Direction::Out)
	{
		// A numpy scalar or a zero-axis array is a number here, see
		// UnboxNumpyScalar.
		PyObject* scalar = UnboxNumpyScalar(item);
		const bool number = (scalar != nullptr);
		Py_XDECREF(scalar);
		// A device array is written where it is, and nothing comes back
		// for any direction; it has no read-only flag.
		const bool device = IsDeviceArray(item);
		const bool array = !number && !device && IsInstanceNamed(item, "numpy.ndarray");
		if (!array && !device && !PyList_Check(item))
		{
			PushError("Parameter " + std::to_string(position) + " is annotated Out and was "
				"given a " + Py_TYPE(item)->tp_name + ", which nothing is copied back into; "
				"Out is for an array or a list");
			throw 1;
		}
		if (array)
		{
			Py_buffer view;
			if (PyObject_GetBuffer(item, &view, PyBUF_STRIDES) != 0)
				PyErr_Clear();   // MapNumpyArray says why
			else
			{
				const bool readonly = (view.readonly != 0);
				PyBuffer_Release(&view);
				if (readonly)
				{
					PushError("Parameter " + std::to_string(position) + " is annotated Out and "
						"was given a read-only array, which is never copied back; make it "
						"writeable, or remove Out");
					throw 1;
				}
			}
		}
	}
	direction = parameterdirection;
	struct Reset
	{
		Direction& d;
		~Reset() { d = Direction::InOut; }
	} reset = { direction };
	(void)reset;
	MarshalForType(expectedType, item, current);
}

char* Marshaller::MarshalForType(const std::string& expectedType, PyObject* item, char* current)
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
			PushError("An argument for an `int` parameter does not fit in 32 bits");
			throw 1;
		}
		*((int*)current) = (int)val;
		return current + sizeof(int64_t);
	}
	else if (::strcmp(expectedType.c_str(), "double") == 0)
	{
		if (!(PyFloat_Check(item) || PyLong_Check(item)))
			throw HybridPythonResult::NOT_IMPLEMENTED;
		const double value = PyFloat_AsDouble(item);
		if (singlePrecision)
			*((float*)current) = static_cast<float>(value);
		else
			*((double*)current) = value;
		if (PyErr_Occurred())
			throw HybridPythonResult::NOT_IMPLEMENTED;
		return current + sizeof(double);
	}
	else if (singlePrecision && expectedType == "hybpython::complex")
	{
		const Py_complex value = PyComplex_AsCComplex(item);
		if (PyErr_Occurred())
			throw HybridPythonResult::NOT_IMPLEMENTED;
		const float parts[] = { static_cast<float>(value.real), static_cast<float>(value.imag) };
		memcpy(current, parts, sizeof(parts));
		return current + sizeof(parts);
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
		if (!IsInstanceNamed(item, "numpy.ndarray") && !IsDeviceArray(item))
		{
			PushError(std::string("A parameter annotated NDArray[") +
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
			const bool device = IsDeviceArray(item);
			PushError(std::string("A parameter annotated NDArray[") +
				wanted->numpyname + "] was given " + (device ? "a device array" : "an array") +
				" of " + ((got != nullptr) ? got->numpyname : "another dtype") +
				(device ? "; make it with device_array(a.astype(numpy." : "; convert it with a.astype(numpy.") +
				wanted->numpyname + (device ? "))" : ")") + ", or change the annotation");
			throw 1;
		}
		return next;
	}
	else if (::strcmp(expectedType.c_str(), "hybpython::thing") == 0)
	{
		thing t{};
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
			if (singlePrecision)
				t._single = static_cast<float>(PyFloat_AsDouble(item));
			else
				t._double = PyFloat_AsDouble(item);
			*((thing*)current) = t;
			return current + sizeof(thing);
		}
		else if (::strcmp(item->ob_type->tp_name, "complex") == 0)
		{
			t._type = pytype::py_complex;
			if (singlePrecision)
			{
				t._singleReIm[0] = static_cast<float>(PyComplex_RealAsDouble(item));
				t._singleReIm[1] = static_cast<float>(PyComplex_ImagAsDouble(item));
			}
			else
			{
				t._reim[0] = PyComplex_RealAsDouble(item);
				t._reim[1] = PyComplex_ImagAsDouble(item);
			}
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
			t._type = NumpyTag(ndim, dtype);
			*((thing*)current) = t;
			return current + sizeof(thing);
		}
		// The descriptor it was given when it was made, pointing at its
		// memory: nothing to map, to copy, or to release.
		else if (IsDeviceArray(item))
		{
			const DeviceArrayObject* array = (const DeviceArrayObject*)item;
			const std::string why = DeviceArrayUnusable(array);
			if (!why.empty())
			{
				PushError("A device array argument " + why);
				throw 1;
			}
			CheckArrayPrecision(array->dtype);
			t._ptr = (void*)(uintptr_t)(array->descriptor);
			t._type = NumpyTag(array->ndim, array->dtype);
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
				PushError("A lambda captures a name that has no value yet");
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

void Marshaller::UnMarshal(PyObject* item)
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
		// An In list is not read back, and neither is what it holds: its
		// arrays and lists are released with the marshaller.
		if (listreadback[item])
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
