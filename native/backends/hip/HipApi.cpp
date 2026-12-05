// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// Finds the HIP runtime and hiprtc at run time; see HipApi.h.

#if defined(_WIN32)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "backends/hip/HipApi.h"
#include "backends/DynamicLibrary.h"

#include <cstdlib>
#include <vector>

namespace hiprt
{
	using namespace hybpy::dyn;

	hipError_t (*hipInit)(unsigned int) = nullptr;
	hipError_t (*hipRuntimeGetVersion)(int*) = nullptr;
	hipError_t (*hipGetDeviceCount)(int*) = nullptr;
	hipError_t (*hipSetDevice)(int) = nullptr;
	hipError_t (*hipDeviceTotalMem)(size_t*, int) = nullptr;
	hipError_t (*hipGetDevicePropertiesR0600)(void*, int) = nullptr;
	const char* (*hipGetErrorName)(hipError_t) = nullptr;
	hipError_t (*hipModuleLoadData)(hipModule_t*, const void*) = nullptr;
	hipError_t (*hipModuleUnload)(hipModule_t) = nullptr;
	hipError_t (*hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*) = nullptr;
	hipError_t (*hipModuleGetGlobal)(hipDeviceptr_t*, size_t*, hipModule_t, const char*) = nullptr;
	hipError_t (*hipMalloc)(void**, size_t) = nullptr;
	hipError_t (*hipFree)(void*) = nullptr;
	hipError_t (*hipMemcpyHtoD)(hipDeviceptr_t, const void*, size_t) = nullptr;
	hipError_t (*hipMemcpyDtoH)(void*, hipDeviceptr_t, size_t) = nullptr;
	hipError_t (*hipMemGetInfo)(size_t*, size_t*) = nullptr;
	hipError_t (*hipHostRegister)(void*, size_t, unsigned int) = nullptr;
	hipError_t (*hipHostUnregister)(void*) = nullptr;
	hipError_t (*hipHostGetDevicePointer)(void**, void*, unsigned int) = nullptr;
	hipError_t (*hipModuleLaunchKernel)(hipFunction_t, unsigned int, unsigned int, unsigned int,
		unsigned int, unsigned int, unsigned int, unsigned int, hipStream_t, void**, void**) = nullptr;
	hipError_t (*hipDeviceSynchronize)() = nullptr;

	hiprtcResult (*hiprtcVersion)(int*, int*) = nullptr;
	hiprtcResult (*hiprtcCreateProgram)(hiprtcProgram*, const char*, const char*, int,
		const char* const*, const char* const*) = nullptr;
	hiprtcResult (*hiprtcCompileProgram)(hiprtcProgram, int, const char* const*) = nullptr;
	hiprtcResult (*hiprtcGetCodeSize)(hiprtcProgram, size_t*) = nullptr;
	hiprtcResult (*hiprtcGetCode)(hiprtcProgram, char*) = nullptr;
	hiprtcResult (*hiprtcGetProgramLogSize)(hiprtcProgram, size_t*) = nullptr;
	hiprtcResult (*hiprtcGetProgramLog)(hiprtcProgram, char*) = nullptr;
	hiprtcResult (*hiprtcDestroyProgram)(hiprtcProgram*) = nullptr;
	const char* (*hiprtcGetErrorString)(hiprtcResult) = nullptr;

#if defined(__linux__)
	namespace
	{
		// ROCM_PATH, then the usual place, for a machine whose loader search
		// does not reach ROCm's lib directory.
		std::vector<std::string> RocmDirectories()
		{
			std::vector<std::string> dirs;
			const char* root = ::getenv("ROCM_PATH");
			if ((root != nullptr) && (*root != '\0'))
				dirs.push_back(std::string(root) + "/lib");
			dirs.push_back("/opt/rocm/lib");
			return dirs;
		}
	}
#endif

	bool LoadHip(std::string* why)
	{
		static int state = 0;           // 0 not tried, 1 loaded, -1 failed
		static std::string failure;
		if (state != 0)
		{
			*why = failure;
			return state > 0;
		}
#if !defined(__linux__)
		// HIP exists on Windows, but nothing here has been tried there.
		failure = "the HIP backend runs on Linux only";
		state = -1;
		*why = failure;
		return false;
#else
		std::string tried;
		Library lib = OpenFirst({ "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so" },
			RocmDirectories(), &tried);
		if (lib == nullptr)
		{
			failure = "the HIP runtime could not be loaded -- is ROCm installed? Tried:" + tried;
			state = -1;
			*why = failure;
			return false;
		}
		std::string missing;
		bool ok = true;
		ok &= Bind(lib, "hipInit", hipInit, &missing);
		ok &= Bind(lib, "hipRuntimeGetVersion", hipRuntimeGetVersion, &missing);
		ok &= Bind(lib, "hipGetDeviceCount", hipGetDeviceCount, &missing);
		ok &= Bind(lib, "hipSetDevice", hipSetDevice, &missing);
		ok &= Bind(lib, "hipDeviceTotalMem", hipDeviceTotalMem, &missing);
		ok &= Bind(lib, "hipGetDevicePropertiesR0600", hipGetDevicePropertiesR0600, &missing);
		ok &= Bind(lib, "hipGetErrorName", hipGetErrorName, &missing);
		ok &= Bind(lib, "hipModuleLoadData", hipModuleLoadData, &missing);
		ok &= Bind(lib, "hipModuleUnload", hipModuleUnload, &missing);
		ok &= Bind(lib, "hipModuleGetFunction", hipModuleGetFunction, &missing);
		ok &= Bind(lib, "hipModuleGetGlobal", hipModuleGetGlobal, &missing);
		ok &= Bind(lib, "hipMalloc", hipMalloc, &missing);
		ok &= Bind(lib, "hipFree", hipFree, &missing);
		ok &= Bind(lib, "hipMemcpyHtoD", hipMemcpyHtoD, &missing);
		ok &= Bind(lib, "hipMemcpyDtoH", hipMemcpyDtoH, &missing);
		ok &= Bind(lib, "hipMemGetInfo", hipMemGetInfo, &missing);
		ok &= Bind(lib, "hipHostRegister", hipHostRegister, &missing);
		ok &= Bind(lib, "hipHostUnregister", hipHostUnregister, &missing);
		ok &= Bind(lib, "hipHostGetDevicePointer", hipHostGetDevicePointer, &missing);
		ok &= Bind(lib, "hipModuleLaunchKernel", hipModuleLaunchKernel, &missing);
		ok &= Bind(lib, "hipDeviceSynchronize", hipDeviceSynchronize, &missing);
		if (!ok)
		{
			failure = "this HIP runtime is too old for this extension; it lacks " + missing;
			state = -1;
			*why = failure;
			return false;
		}
		state = 1;
		return true;
#endif
	}

	bool LoadHiprtc(std::string* why)
	{
		static int state = 0;
		static std::string failure;
		if (state != 0)
		{
			*why = failure;
			return state > 0;
		}
#if !defined(__linux__)
		failure = "the HIP backend runs on Linux only";
		state = -1;
		*why = failure;
		return false;
#else
		std::string tried;
		Library lib = OpenFirst({ "libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so" },
			RocmDirectories(), &tried);
		if (lib == nullptr)
		{
			failure = "hiprtc could not be loaded -- is ROCm installed? Tried:" + tried;
			state = -1;
			*why = failure;
			return false;
		}
		std::string missing;
		bool ok = true;
		ok &= Bind(lib, "hiprtcVersion", hiprtcVersion, &missing);
		ok &= Bind(lib, "hiprtcCreateProgram", hiprtcCreateProgram, &missing);
		ok &= Bind(lib, "hiprtcCompileProgram", hiprtcCompileProgram, &missing);
		ok &= Bind(lib, "hiprtcGetCodeSize", hiprtcGetCodeSize, &missing);
		ok &= Bind(lib, "hiprtcGetCode", hiprtcGetCode, &missing);
		ok &= Bind(lib, "hiprtcGetProgramLogSize", hiprtcGetProgramLogSize, &missing);
		ok &= Bind(lib, "hiprtcGetProgramLog", hiprtcGetProgramLog, &missing);
		ok &= Bind(lib, "hiprtcDestroyProgram", hiprtcDestroyProgram, &missing);
		ok &= Bind(lib, "hiprtcGetErrorString", hiprtcGetErrorString, &missing);
		if (!ok)
		{
			failure = "this hiprtc lacks " + missing;
			state = -1;
			*why = failure;
			return false;
		}
		// hiprtc opens its builtins by bare name, as NVRTC does; found in a
		// directory the loader does not search, it would not find them.
		// Loaded first, by path, from beside hiprtc.
		int major = 0, minor = 0;
		const std::string dir = DirectoryOf(lib, reinterpret_cast<void*>(hiprtcVersion));
		if (!dir.empty() && (hiprtcVersion(&major, &minor) == HIPRTC_SUCCESS))
		{
			std::string ignored;
			Open(dir + "/libhiprtc-builtins.so." + std::to_string(major), &ignored);
		}
		state = 1;
		return true;
#endif
	}
}
