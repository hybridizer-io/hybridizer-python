// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// A backend is everything specific to one GPU vendor: the dialect the shared
// transcoder writes for it, and what the extension asks of its runtime -- a
// context, a compiler, modules, memory, a launch, and the cell a raising
// thread writes to. Its prelude (hybridizer/include/hybpython.<name>.h) ships
// with the package. Three so far: CUDA, HIP and Metal (backends/<vendor>/).
//
// The scope is the calls the extension actually makes, not a GPU API: no
// streams beyond the one launch is handed, no events, no peer access.
//
// Directive: nothing outside backends/ may include a vendor header or call a
// vendor function. A capability the core needs becomes a method here.
// tests/native/layering_check.py checks it, and the layers' order, in CI.

#include "core/TargetDialect.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace hybpy
{
	// A device address. CUdeviceptr under CUDA.
	typedef uint64_t devptr;

	// The outcome of a call, in the backend's terms, and which of the few
	// situations the caller words differently it is.
	struct Status
	{
		enum Kind
		{
			Ok = 0,
			Unavailable,    // the runtime's libraries are not on this machine
			NoContext,      // nothing initialised on this thread
			InvalidValue,   // a parameter the runtime would not take
			Trapped,        // a thread of the kernel stopped the device
			Failed,         // anything else
		};

		Kind kind = Ok;
		int code = 0;       // the backend's own code: a CUresult under CUDA
		std::string name;   // and its name: "CUDA_ERROR_LAUNCH_FAILED", or for
		                    // Unavailable, what was looked for and where

		bool ok() const { return kind == Ok; }
	};

	// One GPU, as its backend describes it.
	struct DeviceInfo
	{
		std::string name;          // "NVIDIA GeForce RTX 3060 Ti"
		size_t totalMemory = 0;    // bytes
		std::string arch;          // "sm_86", "gfx1200"; empty where there is none to give
	};

	class Module;   // a loaded image, owned by the backend that loaded it
	class Kernel;   // an entry point in a Module

	class Backend
	{
	public:
		virtual ~Backend() {}

		virtual const char* name() const = 0;              // "cuda"
		virtual const char* codeLabel() const = 0;         // "CUresult", for messages
		// The dialect a kernel is transcoded in when nothing is asked of it.
		virtual const TargetDialect* dialect() const = 0;
		// The dialect for a kernel that computes Python floats in `real`, or
		// null when this backend does not implement that format: what
		// processfunction(precision=) and a kernel's "precision" are answered
		// from, also where the backend cannot run (target="metal" on Linux).
		// By default dialect(), for its own format only.
		virtual const TargetDialect* dialectFor(RealFormat real) const
		{
			const TargetDialect* own = dialect();
			return (own->real == real) ? own : nullptr;
		}
		// Whether compile()'s intermediate form is text (PTX), kept in the
		// kernel dict as a str, or a binary (a HIP code object), kept as bytes.
		virtual bool intermediateIsText() const { return true; }

		// Whether the runtime's libraries are on this machine: the versions
		// found when they are, what was looked for and where when not.
		virtual bool available(std::string* detail) = 0;

		// The GPUs this backend sees, in its own order; empty when its runtime
		// is not on this machine. An index into it is what init takes.
		virtual std::vector<DeviceInfo> devices() = 0;
		// A context on device `device`, current on this thread. One that is
		// not there is InvalidValue, and its name says how many there are.
		virtual Status init(int device) = 0;
		// The device the last successful init chose; -1 before one.
		virtual int device() const = 0;
		// The current context: 0 for none, and a different value after every
		// init. A module is only usable under the id it was loaded with.
		virtual uint64_t contextId() = 0;

		// Source to the intermediate form, for the current device. Empty
		// `intermediate` means failure, and `log` says why.
		virtual void compile(const std::string& source,
			const std::map<std::string, std::string>& headers,
			const std::vector<std::string>& defines,
			std::string* intermediate, std::string* log) = 0;
		// Intermediate form to a loadable image. Empty `image` means
		// failure, and `errorlog` says why.
		virtual void link(const std::string& intermediate, std::string* image,
			std::string* infolog, std::string* errorlog) = 0;

		virtual Status loadModule(const void* image, Module** out) = 0;
		virtual void unloadModule(Module* module) = 0;
		virtual Status kernel(Module* module, const char* name, Kernel** out) = 0;
		// The device-side pointer a lambda argument's symbol holds.
		virtual Status functionPointer(Module* module, const char* symbol, void** out) = 0;

		virtual Status alloc(size_t bytes, devptr* out) = 0;
		virtual void release(devptr p) = 0;
		virtual Status toDevice(devptr dst, const void* src, size_t bytes) = 0;
		virtual Status toHost(void* dst, devptr src, size_t bytes) = 0;
		// The device's memory, free and total, as its runtime reports it: the
		// whole device, other processes included.
		virtual Status memoryInfo(size_t* freeBytes, size_t* totalBytes) = 0;
		// Page-locks a host range and answers the device address it is
		// mapped at, or 0. A range overlapping one already mapped is not a
		// failure: two arguments can be views of one array.
		virtual devptr mapHost(void* host, size_t bytes) = 0;
		virtual void unmapHost(void* host) = 0;

		virtual Status launch(Kernel* kernel, const unsigned grid[3], const unsigned block[3],
			unsigned sharedBytes, void* stream, void** args) = 0;
		virtual Status synchronize() = 0;
		// The code the first raising thread left in `module`, 0 for none;
		// cleared once read, because the module stays loaded.
		virtual int takeRaised(Module* module) = 0;
	};

	// Every backend this build has, in the order init() tries them.
	std::vector<Backend*> AllBackends();
	// The backend of that name, or null.
	Backend* BackendNamed(const std::string& name);

	// The backend the entry points use: the last one initialised, CUDA until
	// one is.
	Backend& ActiveBackend();
	void SetActiveBackend(Backend& backend);
	// Whether one has been initialised: by init, initcuda, or the first entry
	// point that needed one.
	bool HasActiveBackend();

	// The order a backend's devices are tried in when none is named: the most
	// memory first, then the lowest index. On a machine with identical GPUs,
	// device 0.
	std::vector<int> DeviceOrder(const std::vector<DeviceInfo>& devices);

	// Chooses and initialises a backend and a device: `only`, or else every
	// backend in AllBackends' order -- the most mature first, so a machine
	// with an NVIDIA and an AMD GPU uses CUDA -- and `device`, or else each in
	// DeviceOrder. Answers the backend, made active, or null, with why each
	// candidate could not be used in `reasons`.
	Backend* InitFirstUsable(Backend* only, int device, std::string* reasons);

	// Each backend's instance, defined beside it.
	Backend& CudaBackendInstance();
	Backend& HipBackendInstance();
	Backend& MetalBackendInstance();
}
