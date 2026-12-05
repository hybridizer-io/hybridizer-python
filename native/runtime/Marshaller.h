// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// Turns launch's Python arguments into what the kernel's parameters hold on
// the device, and releases it all afterwards, through the backend: nothing
// here knows which GPU runtime it is talking to.

#include "core/ImportPython.h"
#include "runtime/Backend.h"
#include "runtime/Thing.h"
#include "transcoder/CUDAKernelWriter.h"
#include "core/HybridPythonResult.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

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
	hybpy::Backend& backend;

	explicit Marshaller(hybpy::Backend& b) : backend(b) {}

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

	std::map<PyObject*, hybpy::devptr> ghosts;
	std::map<PyObject*, std::vector <void*>> mappeddata;
	std::map<PyObject*, std::vector<void*>> hostgarbage;
	std::map<PyObject*, std::vector<hybpy::devptr>> devicegarbage;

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
	// Either way, the arrays are made visible to the device once every
	// argument is known, not as each one is met, because two arguments can be
	// views of the same memory -- a[::2] and a[1::2], two columns of a
	// matrix. So the host ranges are merged first and each merged range is
	// handled once:
	//  - copied, it is one device buffer, so that views sharing memory on the
	//    host share it on the device rather than each coming back over the
	//    other's results;
	//  - mapped, it is one page-locked registration. Each view registered on
	//    its own leant on the driver accepting memory already registered:
	//    Linux does, Windows refuses the second registration, and a view
	//    reaching past the first one was then read through an unmapped
	//    address (CUDA_ERROR_ILLEGAL_ADDRESS). Ranges sharing a page are
	//    merged too, since registration is by page.
	bool copyarrays = false;

	struct PendingArray
	{
		hybpy::devptr descriptor; // where the device-side data pointer goes
		char* low;                // the host range the array occupies
		size_t span;
		int64_t minoff;           // buf - low is -minoff, see MapNumpyArray
		bool readonly;
	};
	std::vector<PendingArray> pendingarrays;

	struct ArrayRegion
	{
		char* low;
		size_t span;
		hybpy::devptr device;
		bool writeback;   // copied, and something in it may be written
		bool mapped;      // page-locked rather than copied
	};
	std::vector<ArrayRegion> arrayregions;

	// The page a byte is on, for merging mapped ranges: 4 KiB, the smallest
	// page any of the hosts uses.
	static size_t PageOf(const char* p) { return (size_t)p >> 12; }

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

	// Maps or copies every array met so far, one merged range at a time, and
	// tells each array's descriptor where its cells are. See copyarrays.
	void FinishArrays()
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
					last.writeback = last.writeback || !p.readonly;
					regionof[order[k]] = arrayregions.size() - 1;
					continue;
				}
			}
			ArrayRegion region;
			region.low = p.low;
			region.span = p.span;
			region.device = 0;
			region.writeback = !p.readonly;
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
					CUDAKernelWriter::PushError("Could not page-lock a numpy argument's memory");
					throw 1;
				}
				region.mapped = true;
				continue;
			}
			if (!backend.alloc(region.span, &(region.device)).ok())
			{
				region.device = 0;
				CUDAKernelWriter::PushError("Could not allocate " + std::to_string(region.span) +
					" bytes of device memory for a numpy argument; arrays=\"map\" needs none");
				throw 1;
			}
			if (!backend.toDevice(region.device, region.low, region.span).ok())
			{
				CUDAKernelWriter::PushError("Could not copy a numpy argument to the device");
				throw 1;
			}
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
				CUDAKernelWriter::PushError("Could not copy a numpy argument's shape to the device");
				throw 1;
			}
		}
		pendingarrays.clear();
	}

	// Brings back what the kernel wrote into the copies, releases them, and
	// unregisters what was mapped.
	//
	// A read-only array is not brought back: nothing the kernel was entitled
	// to write is in it, and the copy is most of what an input costs. That
	// is how a caller says "this one is an input" -- a.flags.writeable =
	// False -- in numpy's own words rather than in a new argument.
	void ReleaseArrays()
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
			if (region.writeback &&
				!backend.toHost(region.low, region.device, region.span).ok())
				failed = true;
			backend.release(region.device);
		}
		arrayregions.clear();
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
			return (void*)(uintptr_t)((*found).second);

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
			CUDAKernelWriter::PushError("Could not allocate device memory for a numpy argument's shape");
			throw 1;
		}
		// no host garbage as we do ZeroCopy.
		devicegarbage[item].push_back(d_ar);
		if (!backend.toDevice(d_ar, &(ar[0]), arsize).ok())
		{
			CUDAKernelWriter::PushError("Could not copy a numpy argument's shape to the device");
			throw 1;
		}

		PendingArray pending;
		pending.descriptor = d_ar;
		pending.low = low;
		pending.span = span;
		pending.minoff = minoff;
		pending.readonly = (data->readonly != 0);
		pendingarrays.push_back(pending);

		ghosts[item] = d_ar;
		return (void*)(uintptr_t)d_ar;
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
			return (void*)(uintptr_t)((*found).second);

		if (!PyList_Check(item))
			throw HybridPythonResult::INVALID_ARGUMENT;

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
			CUDAKernelWriter::PushError("Could not page-lock a list or tuple argument's memory");
			throw 1;
		}
		mappeddata[item].push_back(data);

		if (!backend.toDevice(d_ar, &res, 2 * sizeof(int64_t)).ok())
			throw HybridPythonResult::MARSHALLING_ERROR;

		return (void*)(uintptr_t)d_ar;
	}

	void UnMapTuple(PyObject* item)
	{
		// well tuples seem immutable...
	}

	void* MapTuple(PyObject* item)
	{
		auto found = ghosts.find(item);
		if (found != ghosts.end())
			return (void*)(uintptr_t)((*found).second);

		if (!PyTuple_Check(item))
			throw HybridPythonResult::INVALID_ARGUMENT;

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
			CUDAKernelWriter::PushError("Could not page-lock a list or tuple argument's memory");
			throw 1;
		}
		mappeddata[item].push_back(data);

		if (!backend.toDevice(d_ar, &res, 2 * sizeof(int64_t)).ok())
			throw HybridPythonResult::MARSHALLING_ERROR;

		return (void*)(uintptr_t)d_ar;
	}

	// A lambda keeps what it was transcoded to on itself, under
	// __hybrid_cuda__. That copy is only good for the target the backend
	// compiles, so one transcoded for another target, or before the dict said
	// which, is transcoded again.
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
		if (!LambdaTranscodedFor(item, backend.dialect()))
		{
			CUDAKernelWriter::BuildLambda(item, backend.dialect());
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
		functioncudacode[item] = CUDAKernelWriter::TO_STRING(source);
		
		PyObject* lambdapointername = PyDict_GetItemString(hybridizerdict, "lambdapointername");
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
