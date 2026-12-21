// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// The part of the HIP runtime and of hiprtc this extension calls, declared
// here rather than included, and reached through function pointers loaded at
// run time -- the same arrangement as backends/cuda/CudaApi.h, for the same
// reasons: no ROCm needed to build, nor to import.
//
// Names are the ones ROCm 7's headers map each call to: hipGetDeviceProperties
// is hipGetDevicePropertiesR0600, whose struct layout is fixed by that
// version suffix.

#include <cstddef>
#include <string>

namespace hiprt
{
	typedef int hipError_t;
	typedef int hipDevice_t;
	typedef void* hipDeviceptr_t;
	typedef struct ihipModule_t* hipModule_t;
	typedef struct ihipModuleSymbol_t* hipFunction_t;
	typedef struct ihipStream_t* hipStream_t;

	typedef int hiprtcResult;
	typedef struct _hiprtcProgram* hiprtcProgram;

	enum : int
	{
		hipSuccess = 0,
		hipErrorInvalidValue = 1,
		hipErrorNotInitialized = 3,
		hipErrorNoDevice = 100,
		hipErrorInvalidContext = 201,
		hipErrorIllegalAddress = 700,
		hipErrorHostMemoryAlreadyRegistered = 712,
		hipErrorLaunchFailure = 719,

		hipHostRegisterMapped = 0x2,

		HIPRTC_SUCCESS = 0,
	};

	// hipDeviceProp_tR0600: 1472 bytes on ROCm 7.2, name (char[256]) first,
	// gcnArchName (char[256]) at byte 1160. Read through a buffer larger than the struct, and only
	// trusted when it starts with "gfx".
	enum : size_t { kDevicePropBytes = 4096, kGcnArchNameOffset = 1160 };

	// The runtime. Null until LoadHip succeeds.
	extern hipError_t (*hipInit)(unsigned int flags);
	extern hipError_t (*hipRuntimeGetVersion)(int* version);
	extern hipError_t (*hipGetDeviceCount)(int* count);
	extern hipError_t (*hipSetDevice)(int device);
	extern hipError_t (*hipDeviceTotalMem)(size_t* bytes, int device);
	extern hipError_t (*hipGetDevicePropertiesR0600)(void* prop, int device);
	extern const char* (*hipGetErrorName)(hipError_t error);
	extern hipError_t (*hipModuleLoadData)(hipModule_t* module, const void* image);
	extern hipError_t (*hipModuleUnload)(hipModule_t module);
	extern hipError_t (*hipModuleGetFunction)(hipFunction_t* function, hipModule_t module, const char* name);
	extern hipError_t (*hipModuleGetGlobal)(hipDeviceptr_t* dptr, size_t* bytes, hipModule_t module, const char* name);
	extern hipError_t (*hipMalloc)(void** ptr, size_t bytes);
	extern hipError_t (*hipFree)(void* ptr);
	extern hipError_t (*hipMemcpyHtoD)(hipDeviceptr_t dst, const void* src, size_t bytes);
	extern hipError_t (*hipMemcpyDtoH)(void* dst, hipDeviceptr_t src, size_t bytes);
	extern hipError_t (*hipMemGetInfo)(size_t* freeBytes, size_t* totalBytes);
	extern hipError_t (*hipHostRegister)(void* p, size_t bytes, unsigned int flags);
	extern hipError_t (*hipHostUnregister)(void* p);
	extern hipError_t (*hipHostGetDevicePointer)(void** dptr, void* p, unsigned int flags);
	extern hipError_t (*hipModuleLaunchKernel)(hipFunction_t f, unsigned int gx, unsigned int gy, unsigned int gz,
		unsigned int bx, unsigned int by, unsigned int bz, unsigned int sharedBytes, hipStream_t stream,
		void** params, void** extra);
	extern hipError_t (*hipDeviceSynchronize)();

	// hiprtc. Null until LoadHiprtc succeeds.
	extern hiprtcResult (*hiprtcVersion)(int* major, int* minor);
	extern hiprtcResult (*hiprtcCreateProgram)(hiprtcProgram* prog, const char* src, const char* name,
		int nheaders, const char* const* headers, const char* const* names);
	extern hiprtcResult (*hiprtcCompileProgram)(hiprtcProgram prog, int nopts, const char* const* opts);
	extern hiprtcResult (*hiprtcGetCodeSize)(hiprtcProgram prog, size_t* size);
	extern hiprtcResult (*hiprtcGetCode)(hiprtcProgram prog, char* code);
	extern hiprtcResult (*hiprtcGetProgramLogSize)(hiprtcProgram prog, size_t* size);
	extern hiprtcResult (*hiprtcGetProgramLog)(hiprtcProgram prog, char* log);
	extern hiprtcResult (*hiprtcDestroyProgram)(hiprtcProgram* prog);
	extern const char* (*hiprtcGetErrorString)(hiprtcResult result);

	// Load once; later calls answer the first outcome. On failure `why` says
	// which library, where it was looked for, and what the loader said.
	bool LoadHip(std::string* why);
	bool LoadHiprtc(std::string* why);
	const std::string& HiprtcName();
}
