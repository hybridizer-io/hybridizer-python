// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// hybridizer.DeviceArray: an array that lives in device memory across
// launches, made by device_array(a); see module/DeviceArray.cpp, which
// defines the type and DeviceArrayUnusable. Declared here, in runtime/, for
// the marshaller, which hands its memory to a kernel as it is.

#pragma once

#include "core/Python.h"
#include "runtime/Backend.h"

#include <cstddef>
#include <cstdint>
#include <string>

struct DeviceArrayObject
{
	PyObject_HEAD
	// The backend that allocated it, and its contextId() then: the only
	// backend and context it can be used, or released, in.
	hybpy::Backend* backend;
	uint64_t context;
	int device;
	// The cells, contiguous and in C order, and the descriptor a kernel's
	// thing points at -- { char* data; npshape shape[ndim]; }, as the
	// marshaller builds for a numpy array -- written once, when it is made.
	// Both 0 once freed.
	hybpy::devptr cells;
	hybpy::devptr descriptor;
	int ndim;
	int dtype;              // a Marshaller::npdtype
	size_t itemsize;
	size_t nbytes;
	int64_t shape[4];       // Marshaller::MAX_NUMPY_DIM
	PyObject* dtypeobject;  // the numpy dtype it was made from, for to_host and .dtype
};

extern PyTypeObject DeviceArrayType;

inline bool IsDeviceArray(PyObject* item)
{
	return PyObject_TypeCheck(item, &DeviceArrayType) != 0;
}

// Why the array cannot be used now, as the end of a sentence about it --
// "has been freed", "was allocated under metal, and ..." -- or empty when it
// can: not freed, its backend the active one, and its context current.
std::string DeviceArrayUnusable(const DeviceArrayObject* array);
