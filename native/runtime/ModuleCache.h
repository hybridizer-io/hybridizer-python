// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// A kernel's loaded module, cached in its dict; see ModuleCache.cpp.

#pragma once

#include "core/Python.h"

#include <string>

namespace hybpy { class Module; }

hybpy::Module* FindCachedModule(PyObject* kernel, const char* key, PyObject* image,
	const std::string& source);

bool StoreCachedModule(PyObject* kernel, const char* key, hybpy::Module* handle,
	PyObject* image, const std::string& source);
