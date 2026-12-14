// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// What the files of the extension module share: the error helpers and
// HYB_CATCH_ALL (Module.cpp), and the functions one file defines and another
// calls. Each is declared here as it is defined, minus `static`.

#pragma once

#include "core/Python.h"
#include "core/Errors.h"
#include "core/TargetDialect.h"
#include "runtime/Backend.h"

#include <map>
#include <string>
#include <vector>

// Module.cpp
PyObject* SetHybridErrorRaw(const std::string& message_in);
PyObject* SetHybridError(const char* where, const std::string& detail);
bool SetDictString(PyObject* dict, const char* key, const std::string& value);
PyObject* SetBackendError(const char* what, const hybpy::Status& status,
	const char* hint = nullptr);
bool EnsureBackend(const char* where);
// hybridizer.PrecisionWarning: the category WarnSinglePrecision warns in.
extern PyObject* PrecisionWarning;

// Compile.cpp
PyObject* hybridizer_processfunction(PyObject* self, PyObject* args, PyObject* kwargs);
const char* KernelTarget(PyObject* kernel);
RealFormat KernelRealFormat(PyObject* kernel);
bool MatchActiveBackend(PyObject* kernel, const char* where);
bool WarnSinglePrecision(const char* where, const char* backend);
PyObject* hybridizer_warn_precision(PyObject* self, PyObject* args);
PyObject* hybridizer_processlambda(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* hybridizer_disassemble(PyObject* self, PyObject* args);
bool KernelChecksBounds(PyObject* kernel);
std::vector<std::string> KernelDefines(PyObject* kernel);
PyObject* KernelSource(PyObject* kernel);
std::map<std::string, std::string> GetHybPythonHeaders();
bool JitKernel(PyObject* kernel, bool boundscheck, const char* where, bool autoBackend = false);
bool LinkKernel(PyObject* kernel, const char* where);
PyObject* hybridizer_cudajitcode(PyObject* self, PyObject* args);
PyObject* hybridizer_ptxlinkcode(PyObject* self, PyObject* args);
PyObject* hybridizer_compile(PyObject* self, PyObject* args, PyObject* kwargs);

// Launch.cpp
PyObject* hybridizer_launch(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* hybridizer_inspect(PyObject* self, PyObject* args);
PyObject* hybridizer_transfer_info(PyObject* self, PyObject* args);

// DeviceArray.cpp
PyObject* hybridizer_device_array(PyObject* self, PyObject* args, PyObject* kwargs);
PyObject* hybridizer_device_empty(PyObject* self, PyObject* args, PyObject* kwargs);
bool AddDeviceArrayType(PyObject* module);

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
		const std::string pushed = DrainErrorStack();        \
		return SetHybridErrorRaw(std::string(where) + ": " + (pushed.empty()  \
			? std::string("a C++ exception carrying no message") : pushed));   \
	}
