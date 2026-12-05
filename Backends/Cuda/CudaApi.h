// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// The part of the CUDA driver API and of NVRTC this extension calls, declared
// here rather than included, and reached through function pointers loaded at
// run time (CudaApi.cpp).
//
// Why: the extension then builds without a CUDA toolkit and imports without a
// driver -- processfunction works on a Mac, and one wheel can carry every
// backend, each loading its vendor's libraries only when it is used.
//
// The symbol names are the ones cuda.h 13.0 maps each call to (cuMemAlloc is
// cuMemAlloc_v2...), so the calls are the very ones a build against that
// header made. The types are only as precise as the calls need: handles are
// opaque pointers, enums are ints.
//
// Directive: a new driver call is added here with the name cuda.h #defines it
// to, never the bare name -- the bare cuMemAlloc is the 32-bit API from 2010.

#include <cstddef>
#include <string>

namespace cudrv
{
	typedef int CUresult;
	typedef int CUdevice;
	typedef unsigned long long CUdeviceptr;
	typedef struct CUctx_st* CUcontext;
	typedef struct CUmod_st* CUmodule;
	typedef struct CUfunc_st* CUfunction;
	typedef struct CUlinkState_st* CUlinkState;
	typedef struct CUstream_st* CUstream;
	typedef int CUjit_option;
	typedef int CUjitInputType;
	typedef int CUdevice_attribute;

	typedef int nvrtcResult;
	typedef struct _nvrtcProgram* nvrtcProgram;

	enum : int
	{
		CUDA_SUCCESS = 0,
		CUDA_ERROR_INVALID_VALUE = 1,
		CUDA_ERROR_NOT_INITIALIZED = 3,
		CUDA_ERROR_INVALID_CONTEXT = 201,
		CUDA_ERROR_ILLEGAL_ADDRESS = 700,
		CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = 712,
		CUDA_ERROR_HARDWARE_STACK_ERROR = 714,
		CUDA_ERROR_ILLEGAL_INSTRUCTION = 715,
		CUDA_ERROR_LAUNCH_FAILED = 719,

		CU_CTX_SCHED_BLOCKING_SYNC = 0x04,
		CU_CTX_MAP_HOST = 0x08,
		CU_MEMHOSTREGISTER_DEVICEMAP = 0x02,

		CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
		CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,

		CU_JIT_WALL_TIME = 2,
		CU_JIT_INFO_LOG_BUFFER = 3,
		CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4,
		CU_JIT_ERROR_LOG_BUFFER = 5,
		CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6,
		CU_JIT_LOG_VERBOSE = 12,
		CU_JIT_INPUT_PTX = 1,

		NVRTC_SUCCESS = 0,
	};

	// The driver. Null until LoadDriver succeeds.
	extern CUresult (*cuInit)(unsigned int flags);
	extern CUresult (*cuDriverGetVersion)(int* version);
	extern CUresult (*cuDeviceGet)(CUdevice* device, int ordinal);
	extern CUresult (*cuDeviceGetCount)(int* count);
	extern CUresult (*cuDeviceGetName)(char* name, int length, CUdevice device);
	extern CUresult (*cuDeviceTotalMem)(size_t* bytes, CUdevice device);
	extern CUresult (*cuDeviceGetAttribute)(int* value, CUdevice_attribute attribute, CUdevice device);
	// cuCtxCreate_v4 from CUDA 13 (a CUctxCreateParams*, null here, before the
	// flags); cuCtxCreate_v2 before. One of the two is set.
	extern CUresult (*cuCtxCreate_v4)(CUcontext* ctx, void* params, unsigned int flags, CUdevice device);
	extern CUresult (*cuCtxCreate_v2)(CUcontext* ctx, unsigned int flags, CUdevice device);
	extern CUresult (*cuCtxGetCurrent)(CUcontext* ctx);
	extern CUresult (*cuCtxGetDevice)(CUdevice* device);
	extern CUresult (*cuCtxSynchronize)();
	extern CUresult (*cuGetErrorName)(CUresult error, const char** name);
	extern CUresult (*cuModuleLoadData)(CUmodule* module, const void* image);
	extern CUresult (*cuModuleUnload)(CUmodule module);
	extern CUresult (*cuModuleGetFunction)(CUfunction* function, CUmodule module, const char* name);
	extern CUresult (*cuModuleGetGlobal)(CUdeviceptr* dptr, size_t* bytes, CUmodule module, const char* name);
	extern CUresult (*cuMemAlloc)(CUdeviceptr* dptr, size_t bytes);
	extern CUresult (*cuMemFree)(CUdeviceptr dptr);
	extern CUresult (*cuMemcpyHtoD)(CUdeviceptr dst, const void* src, size_t bytes);
	extern CUresult (*cuMemcpyDtoH)(void* dst, CUdeviceptr src, size_t bytes);
	extern CUresult (*cuMemGetInfo)(size_t* freeBytes, size_t* totalBytes);
	extern CUresult (*cuMemHostRegister)(void* p, size_t bytes, unsigned int flags);
	extern CUresult (*cuMemHostUnregister)(void* p);
	extern CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr* dptr, void* p, unsigned int flags);
	extern CUresult (*cuLaunchKernel)(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
		unsigned int bx, unsigned int by, unsigned int bz, unsigned int sharedBytes, CUstream stream,
		void** params, void** extra);
	extern CUresult (*cuLinkCreate)(unsigned int n, CUjit_option* options, void** values, CUlinkState* state);
	extern CUresult (*cuLinkAddData)(CUlinkState state, CUjitInputType type, void* data, size_t size,
		const char* name, unsigned int n, CUjit_option* options, void** values);
	extern CUresult (*cuLinkComplete)(CUlinkState state, void** image, size_t* size);
	extern CUresult (*cuLinkDestroy)(CUlinkState state);

	// NVRTC. Null until LoadNvrtc succeeds; nvrtcGetNumSupportedArchs and
	// nvrtcGetSupportedArchs stay null before 11.2.
	extern nvrtcResult (*nvrtcVersion)(int* major, int* minor);
	extern nvrtcResult (*nvrtcGetNumSupportedArchs)(int* count);
	extern nvrtcResult (*nvrtcGetSupportedArchs)(int* archs);
	extern nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram* prog, const char* src, const char* name,
		int nheaders, const char* const* headers, const char* const* names);
	extern nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram prog, int nopts, const char* const* opts);
	extern nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram prog, size_t* size);
	extern nvrtcResult (*nvrtcGetPTX)(nvrtcProgram prog, char* ptx);
	extern nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram prog, size_t* size);
	extern nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram prog, char* log);
	extern nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram* prog);
	extern const char* (*nvrtcGetErrorString)(nvrtcResult result);

	// Load once; later calls answer the first outcome. On failure `why` says
	// which library, where it was looked for, and what the loader said.
	bool LoadDriver(std::string* why);
	bool LoadNvrtc(std::string* why);
}
