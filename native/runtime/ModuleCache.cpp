// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#include "runtime/ModuleCache.h"
#include "runtime/Backend.h"

#include <cstdint>
#include <string>

// A kernel's module, kept loaded between launches.
//
// launch used to load the module and -- once it stopped leaking it -- unload
// it again on every call: 1.9 ms for a launch with no array at all, most of
// it the driver building and tearing down the same module. It lives in the
// kernel dict now, in a capsule whose destructor unloads it, so the kernel
// owns it and it goes when the kernel goes.
//
// A module belongs to the context it was loaded in. Two things say whether a
// cached one may still be used:
//  - the backend's id of the current context, which a second initcuda
//    changes -- its context sits on top of the first, and everything loaded
//    before belongs to the one underneath -- and which is what makes a launch
//    from another thread reload rather than use a foreign handle;
//  - what it was loaded from: the image object by identity, held so that its
//    address cannot be reused, or -- for a kernel given lambdas, which is
//    compiled at launch -- the source it was compiled from.
static const char* const CACHED_MODULE_CAPSULE = "hybridizer.module";

struct CachedModule
{
	hybpy::Module* handle;
	hybpy::Backend* backend;   // the one that loaded it, and alone can unload it
	uint64_t context;     // the backend's contextId() when it was loaded
	PyObject* image;      // strong reference, or null on the lambda path
	std::string source;   // empty unless compiled at launch
};

static bool CachedModuleIsLive(const CachedModule* cached)
{
	// Two backends' context ids can coincide: CUDA's first and HIP's are both 1.
	return (cached->backend == &hybpy::ActiveBackend()) && (cached->context != 0) &&
		(cached->context == cached->backend->contextId());
}

static void DestroyCachedModule(PyObject* capsule)
{
	CachedModule* cached = (CachedModule*)PyCapsule_GetPointer(capsule, CACHED_MODULE_CAPSULE);
	if (cached == nullptr)
	{
		PyErr_Clear();
		return;
	}
	// Only in its own context. Anywhere else the handle means nothing to the
	// driver, and the module goes with its context when that is destroyed.
	if ((cached->handle != nullptr) && (cached->backend != nullptr) && (cached->context != 0) &&
		(cached->context == cached->backend->contextId()))
		cached->backend->unloadModule(cached->handle);
	Py_XDECREF(cached->image);
	delete cached;
}

// The module cached under `key` if it is still the right one, or null -- in
// which case a stale entry has been dropped, and unloaded if it could be.
hybpy::Module* FindCachedModule(PyObject* kernel, const char* key, PyObject* image,
	const std::string& source)
{
	PyObject* capsule = PyDict_GetItemString(kernel, key);
	if (capsule == nullptr)
		return nullptr;
	if (PyCapsule_IsValid(capsule, CACHED_MODULE_CAPSULE))
	{
		const CachedModule* cached =
			(const CachedModule*)PyCapsule_GetPointer(capsule, CACHED_MODULE_CAPSULE);
		if ((cached != nullptr) && CachedModuleIsLive(cached) &&
			(cached->image == image) && (cached->source == source))
			return cached->handle;
	}
	PyErr_Clear();
	if (PyDict_DelItemString(kernel, key) != 0)
		PyErr_Clear();
	return nullptr;
}

// Hands `handle` to the kernel dict. On failure it has been unloaded and a
// Python error is set.
bool StoreCachedModule(PyObject* kernel, const char* key, hybpy::Module* handle,
	PyObject* image, const std::string& source)
{
	CachedModule* cached = new CachedModule();
	cached->handle = handle;
	cached->backend = &hybpy::ActiveBackend();
	cached->context = cached->backend->contextId();
	cached->image = image;
	Py_XINCREF(image);
	cached->source = source;

	PyObject* capsule = PyCapsule_New(cached, CACHED_MODULE_CAPSULE, DestroyCachedModule);
	if (capsule == nullptr)
	{
		hybpy::ActiveBackend().unloadModule(handle);
		Py_XDECREF(image);
		delete cached;
		return false;
	}
	// The dict holds the only reference from here on; if it would not take
	// it, dropping ours runs the destructor, which unloads.
	const int rc = PyDict_SetItemString(kernel, key, capsule);
	Py_DECREF(capsule);
	return rc == 0;
}
