// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// Turns launch's Python arguments into what the kernel's parameters hold on
// the device, and releases it all afterwards, through the backend: nothing
// here knows which GPU runtime it is talking to.

#include "core/Python.h"
#include "runtime/Backend.h"
#include "runtime/Thing.h"
#include "core/Errors.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Marshaller
{
	// Transcodes a lambda for `dialect`, leaving what it was transcoded to on
	// it, under __hybrid_cuda__: KernelWriter::BuildLambda, handed in by the
	// module, since the runtime does not depend on the transcoder.
	typedef PyObject* (*LambdaTranscoder)(PyObject* lambda, const TargetDialect* dialect);

	hybpy::Backend& backend;

	Marshaller(hybpy::Backend& b, bool single, LambdaTranscoder transcode)
		: backend(b), singlePrecision(single), transcodeLambda(transcode) {}

	const bool singlePrecision;
	const LambdaTranscoder transcodeLambda;
	std::string parameterName = "?";
	void CheckArrayPrecision(int dtype) const;

	// Which way a parameter goes, from In[...] or Out[...] around its
	// annotation: the kernel dict's "argdirections". Both ways unless it
	// says otherwise.
	enum class Direction
	{
		InOut,
		In,
		Out,
	};

	// The direction of the argument being marshalled. What a list or a tuple
	// holds takes its direction from the sequence when that is In -- nothing
	// of an In argument comes back -- and goes both ways otherwise: the
	// cells of a list carry the type tags the device reads, so an Out list
	// is still copied in.
	Direction direction = Direction::InOut;

	// Array bytes copied to the device and back by arrays="copy", since the
	// extension was loaded: what the tests read, through _transfer_info, to
	// tell an array that was not copied from one that only came back the
	// same. A device array's own copies count here too (device_array,
	// copy_from, to_host), so that a launch given only device arrays is seen
	// to move nothing. Descriptors and lists are not counted.
	static uint64_t& BytesToDevice() { static uint64_t n = 0; return n; }
	static uint64_t& BytesToHost() { static uint64_t n = 0; return n; }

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

	static const npformat* NumpyFormats(int* count);

	// What a parameter annotated NDArray[...] is declared as, for each dtype:
	// the cell type in hybpython::nparray<...>, which is how "argtypes" spells
	// it, and numpy's name, which is how a message has to.
	struct nptyped
	{
		const char* celltype;
		npdtype dtype;
		const char* numpyname;
	};

	static const nptyped* TypedArrayOf(int dtype, const std::string* celltype);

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
		bool dense;               // its cells cover the whole of its span
		bool upload;              // one argument it was passed as is not Out
		bool writeback;           // one is not In, and the array is writable
	};
	std::vector<PendingArray> pendingarrays;

	struct ArrayRegion
	{
		char* low;
		size_t span;
		hybpy::devptr device;
		bool upload;      // copied, and something in it is read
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
	~Marshaller();

	// Maps or copies every array met so far, one merged range at a time, and
	// tells each array's descriptor where its cells are. See copyarrays.
	//
	// Copied, a range is uploaded unless every view in it is Out: then the
	// device block is allocated and left as it is. An Out view that does not
	// cover its whole span -- a[::2], a column -- is uploaded all the same,
	// because the copy back covers the span, and would otherwise bring the
	// cells between its own back as whatever the device block held.
	void FinishArrays();

	// Brings back what the kernel wrote into the copies, releases them, and
	// unregisters what was mapped.
	//
	// A read-only array is not brought back: nothing the kernel was entitled
	// to write is in it, and the copy is most of what an input costs. That
	// is how a caller says "this one is an input" -- a.flags.writeable =
	// False -- in numpy's own words rather than in a new argument. An In
	// parameter says the same from the kernel's side. A range comes back if
	// any view in it is neither.
	void ReleaseArrays();

	// One of launch's arguments, for parameter `position` (from 1), going
	// the way its annotation says. Out is refused, naming the parameter, for
	// an argument that has no way back: anything but an array or a list, or
	// a read-only array.
	void MarshalParameter(const std::string& expectedType, Direction parameterdirection,
		PyObject* item, char* current, int position);

	// Whether a list is read back after the launch: unless every argument it
	// was passed as is In.
	std::map<PyObject*, bool> listreadback;

	void FreeGarbage(PyObject* item);

	// Whether `item` is a numpy.ndarray, or of a class derived from it.
	static bool IsNumpyArray(PyObject* item);

	// The rank, the dtype (an npdtype) and the item size of a numpy array,
	// read from its own attributes, or a refusal pushed and thrown: a rank
	// outside 1 to MAX_NUMPY_DIM, a byte order that is not native, a dtype no
	// kernel can hold. What launch and device_array both ask before an
	// array's memory is touched.
	static void NumpyArrayKind(PyObject* item, int* ndim_out, int* dtype_out, size_t* itemsize_out);

	void* MapNumpyArray(PyObject* item, int* ndim_out, int* dtype_out);

	void UnMapList(PyObject* item);

	void* MapList(PyObject* item); // -- static mapping... => cannot modify list length

	void UnMapTuple(PyObject* item);

	void* MapTuple(PyObject* item);

	// A lambda keeps what it was transcoded to on itself, under
	// __hybrid_cuda__. That copy is only good for the target the backend
	// compiles, so one transcoded for another target, or before the dict said
	// which, is transcoded again.
	static bool LambdaTranscodedFor(PyObject* item, const TargetDialect* dialect);

	std::string GetFunctionOrLambdaDeviceName(PyObject* item);

	char* MarshalForType(const std::string& expectedType, PyObject* item, char* current);

	void UnMarshal(PyObject* item);
};
