// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// Finds the CUDA driver and NVRTC at run time; see CudaApi.h.

#if defined(_WIN32)
// getenv is what is wanted here: a read of the process's own environment.
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "CudaApi.h"

#include <cstdlib>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cudrv
{
	CUresult (*cuInit)(unsigned int) = nullptr;
	CUresult (*cuDriverGetVersion)(int*) = nullptr;
	CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
	CUresult (*cuDeviceGetAttribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
	CUresult (*cuCtxCreate_v4)(CUcontext*, void*, unsigned int, CUdevice) = nullptr;
	CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
	CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
	CUresult (*cuCtxGetDevice)(CUdevice*) = nullptr;
	CUresult (*cuCtxSynchronize)() = nullptr;
	CUresult (*cuGetErrorName)(CUresult, const char**) = nullptr;
	CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
	CUresult (*cuModuleUnload)(CUmodule) = nullptr;
	CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
	CUresult (*cuModuleGetGlobal)(CUdeviceptr*, size_t*, CUmodule, const char*) = nullptr;
	CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
	CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
	CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
	CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
	CUresult (*cuMemHostRegister)(void*, size_t, unsigned int) = nullptr;
	CUresult (*cuMemHostUnregister)(void*) = nullptr;
	CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr*, void*, unsigned int) = nullptr;
	CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
		unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**) = nullptr;
	CUresult (*cuLinkCreate)(unsigned int, CUjit_option*, void**, CUlinkState*) = nullptr;
	CUresult (*cuLinkAddData)(CUlinkState, CUjitInputType, void*, size_t, const char*,
		unsigned int, CUjit_option*, void**) = nullptr;
	CUresult (*cuLinkComplete)(CUlinkState, void**, size_t*) = nullptr;
	CUresult (*cuLinkDestroy)(CUlinkState) = nullptr;

	nvrtcResult (*nvrtcVersion)(int*, int*) = nullptr;
	nvrtcResult (*nvrtcGetNumSupportedArchs)(int*) = nullptr;
	nvrtcResult (*nvrtcGetSupportedArchs)(int*) = nullptr;
	nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int,
		const char* const*, const char* const*) = nullptr;
	nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
	nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
	nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
	nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
	nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
	nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
	const char* (*nvrtcGetErrorString)(nvrtcResult) = nullptr;

	namespace
	{
#if !defined(__APPLE__)
#if defined(_WIN32)
		typedef HMODULE Library;
		Library Open(const std::string& name, std::string* error)
		{
			// The default directories plus every os.add_dll_directory the
			// package made, which is where the pip NVRTC and the toolkit's
			// bin directory are put (hybridizer/__init__.py).
			Library lib = ::LoadLibraryExA(name.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
			if (lib == nullptr)
				*error = "Windows error " + std::to_string((unsigned long)::GetLastError());
			return lib;
		}
		void* Symbol(Library lib, const char* name)
		{
			return (void*)::GetProcAddress(lib, name);
		}
		// The directory a loaded library was loaded from, or empty.
		std::string DirectoryOf(Library lib, void* /*symbol*/)
		{
			char path[MAX_PATH] = { 0 };
			const DWORD n = ::GetModuleFileNameA(lib, path, MAX_PATH);
			if ((n == 0) || (n >= MAX_PATH))
				return std::string();
			std::string p(path, n);
			const size_t cut = p.find_last_of("\\/");
			return (cut == std::string::npos) ? std::string() : p.substr(0, cut);
		}
		const char* const kSeparator = "\\";
#else
		typedef void* Library;
		Library Open(const std::string& name, std::string* error)
		{
			// RTLD_GLOBAL is not needed: nothing else resolves against these.
			Library lib = ::dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
			if (lib == nullptr)
			{
				const char* e = ::dlerror();
				*error = (e != nullptr) ? e : "unknown error";
			}
			return lib;
		}
		void* Symbol(Library lib, const char* name)
		{
			return ::dlsym(lib, name);
		}
		// The directory the library holding `symbol` was loaded from, or empty.
		std::string DirectoryOf(Library /*lib*/, void* symbol)
		{
			Dl_info info;
			if ((symbol == nullptr) || (::dladdr(symbol, &info) == 0) || (info.dli_fname == nullptr))
				return std::string();
			std::string p(info.dli_fname);
			const size_t cut = p.find_last_of('/');
			return (cut == std::string::npos) ? std::string() : p.substr(0, cut);
		}
		const char* const kSeparator = "/";
#endif

		// The first of `names` that loads, trying each bare (the loader's own
		// search, and a library the package preloaded) and then under each
		// of `dirs`.
		Library OpenFirst(const std::vector<std::string>& names, const std::vector<std::string>& dirs,
			std::string* why)
		{
			std::string tried;
			for (const std::string& name : names)
			{
				std::vector<std::string> paths(1, name);
				for (const std::string& d : dirs)
					paths.push_back(d + "/" + name);
				for (const std::string& path : paths)
				{
					std::string error;
					Library lib = Open(path, &error);
					if (lib != nullptr)
						return lib;
					tried += "\n  " + path + ": " + error;
				}
			}
			*why += tried;
			return nullptr;
		}

		template <typename F>
		bool Bind(Library lib, const char* name, F& slot, std::string* missing)
		{
			slot = reinterpret_cast<F>(Symbol(lib, name));
			if (slot == nullptr)
			{
				*missing += missing->empty() ? "" : ", ";
				*missing += name;
				return false;
			}
			return true;
		}

		// A toolkit's library directories, for a build or a machine where the
		// loader's own search does not reach them: CUDA_PATH, CUDA_HOME and
		// the usual place.
		std::vector<std::string> ToolkitDirectories()
		{
			std::vector<std::string> roots;
			for (const char* variable : { "CUDA_PATH", "CUDA_HOME" })
			{
				const char* root = ::getenv(variable);
				if (root != nullptr && *root != '\0')
					roots.push_back(root);
			}
#if !defined(_WIN32)
			roots.push_back("/usr/local/cuda");
#endif
			std::vector<std::string> dirs;
			for (const std::string& root : roots)
			{
#if defined(_WIN32)
				dirs.push_back(root + "/bin/x64");
				dirs.push_back(root + "/bin");
#else
				dirs.push_back(root + "/lib64");
				dirs.push_back(root + "/lib");
#endif
			}
			return dirs;
		}
#endif
	}

	bool LoadDriver(std::string* why)
	{
		static int state = 0;           // 0 not tried, 1 loaded, -1 failed
		static std::string failure;
		if (state != 0)
		{
			*why = failure;
			return state > 0;
		}
#if defined(__APPLE__)
		failure = "there is no CUDA driver on macOS";
		state = -1;
		*why = failure;
		return false;
#else
#if defined(_WIN32)
		const std::vector<std::string> names = { "nvcuda.dll" };
#else
		const std::vector<std::string> names = { "libcuda.so.1", "libcuda.so" };
#endif
		std::string tried;
		Library lib = OpenFirst(names, std::vector<std::string>(), &tried);
		if (lib == nullptr)
		{
			failure = "the CUDA driver could not be loaded -- is the NVIDIA driver installed? Tried:" + tried;
			state = -1;
			*why = failure;
			return false;
		}
		std::string missing;
		bool ok = true;
		ok &= Bind(lib, "cuInit", cuInit, &missing);
		ok &= Bind(lib, "cuDriverGetVersion", cuDriverGetVersion, &missing);
		ok &= Bind(lib, "cuDeviceGet", cuDeviceGet, &missing);
		ok &= Bind(lib, "cuDeviceGetAttribute", cuDeviceGetAttribute, &missing);
		ok &= Bind(lib, "cuCtxGetCurrent", cuCtxGetCurrent, &missing);
		ok &= Bind(lib, "cuCtxGetDevice", cuCtxGetDevice, &missing);
		ok &= Bind(lib, "cuCtxSynchronize", cuCtxSynchronize, &missing);
		ok &= Bind(lib, "cuGetErrorName", cuGetErrorName, &missing);
		ok &= Bind(lib, "cuModuleLoadData", cuModuleLoadData, &missing);
		ok &= Bind(lib, "cuModuleUnload", cuModuleUnload, &missing);
		ok &= Bind(lib, "cuModuleGetFunction", cuModuleGetFunction, &missing);
		ok &= Bind(lib, "cuModuleGetGlobal_v2", cuModuleGetGlobal, &missing);
		ok &= Bind(lib, "cuMemAlloc_v2", cuMemAlloc, &missing);
		ok &= Bind(lib, "cuMemFree_v2", cuMemFree, &missing);
		ok &= Bind(lib, "cuMemcpyHtoD_v2", cuMemcpyHtoD, &missing);
		ok &= Bind(lib, "cuMemcpyDtoH_v2", cuMemcpyDtoH, &missing);
		ok &= Bind(lib, "cuMemHostRegister_v2", cuMemHostRegister, &missing);
		ok &= Bind(lib, "cuMemHostUnregister", cuMemHostUnregister, &missing);
		ok &= Bind(lib, "cuMemHostGetDevicePointer_v2", cuMemHostGetDevicePointer, &missing);
		ok &= Bind(lib, "cuLaunchKernel", cuLaunchKernel, &missing);
		ok &= Bind(lib, "cuLinkCreate_v2", cuLinkCreate, &missing);
		ok &= Bind(lib, "cuLinkAddData_v2", cuLinkAddData, &missing);
		ok &= Bind(lib, "cuLinkComplete", cuLinkComplete, &missing);
		ok &= Bind(lib, "cuLinkDestroy", cuLinkDestroy, &missing);
		// One of the two: _v4 from CUDA 13, _v2 before.
		std::string absent;
		if (!Bind(lib, "cuCtxCreate_v4", cuCtxCreate_v4, &absent) &&
			!Bind(lib, "cuCtxCreate_v2", cuCtxCreate_v2, &absent))
		{
			ok = false;
			missing += missing.empty() ? "" : ", ";
			missing += "cuCtxCreate_v4 or cuCtxCreate_v2";
		}
		if (!ok)
		{
			failure = "the CUDA driver is too old for this extension; it lacks " + missing;
			state = -1;
			*why = failure;
			return false;
		}
		state = 1;
		return true;
#endif
	}

	bool LoadNvrtc(std::string* why)
	{
		static int state = 0;
		static std::string failure;
		if (state != 0)
		{
			*why = failure;
			return state > 0;
		}
#if defined(__APPLE__)
		failure = "there is no NVRTC on macOS";
		state = -1;
		*why = failure;
		return false;
#else
		// Newest first. NVIDIA's names follow no rule worth computing: the
		// Windows DLL carries major and minor, and 11.0 differs from 11.2+.
#if defined(_WIN32)
		const std::vector<std::string> names = { "nvrtc64_130_0.dll", "nvrtc64_120_0.dll",
			"nvrtc64_112_0.dll", "nvrtc64_111_0.dll", "nvrtc64_110_0.dll" };
#else
		const std::vector<std::string> names = { "libnvrtc.so.13", "libnvrtc.so.12",
			"libnvrtc.so.11.2", "libnvrtc.so" };
#endif
		std::string tried;
		Library lib = OpenFirst(names, ToolkitDirectories(), &tried);
		if (lib == nullptr)
		{
			failure = "NVRTC could not be loaded -- pip install nvidia-cuda-nvrtc, or install a "
				"CUDA toolkit. Tried:" + tried;
			state = -1;
			*why = failure;
			return false;
		}
		std::string missing;
		bool ok = true;
		ok &= Bind(lib, "nvrtcVersion", nvrtcVersion, &missing);
		ok &= Bind(lib, "nvrtcCreateProgram", nvrtcCreateProgram, &missing);
		ok &= Bind(lib, "nvrtcCompileProgram", nvrtcCompileProgram, &missing);
		ok &= Bind(lib, "nvrtcGetPTXSize", nvrtcGetPTXSize, &missing);
		ok &= Bind(lib, "nvrtcGetPTX", nvrtcGetPTX, &missing);
		ok &= Bind(lib, "nvrtcGetProgramLogSize", nvrtcGetProgramLogSize, &missing);
		ok &= Bind(lib, "nvrtcGetProgramLog", nvrtcGetProgramLog, &missing);
		ok &= Bind(lib, "nvrtcDestroyProgram", nvrtcDestroyProgram, &missing);
		ok &= Bind(lib, "nvrtcGetErrorString", nvrtcGetErrorString, &missing);
		// Optional: from 11.2.
		std::string optional;
		Bind(lib, "nvrtcGetNumSupportedArchs", nvrtcGetNumSupportedArchs, &optional);
		Bind(lib, "nvrtcGetSupportedArchs", nvrtcGetSupportedArchs, &optional);
		if (!ok)
		{
			failure = "this NVRTC lacks " + missing;
			state = -1;
			*why = failure;
			return false;
		}
		// NVRTC opens its builtins library by bare name at the first compile,
		// with the system's search alone: no RUNPATH on Linux, and on Windows
		// a plain LoadLibrary that ignores os.add_dll_directory. From a pip
		// install, or a toolkit directory nobody put on the search path, every
		// compile then failed with "failed to open nvrtc-builtins64_130.dll"
		// (libnvrtc-builtins.so.13.0 on Linux). Loaded here first, by path,
		// from wherever NVRTC itself came from; the loader then finds it
		// already loaded, by name.
		int major = 0, minor = 0;
		const std::string dir = DirectoryOf(lib, reinterpret_cast<void*>(nvrtcVersion));
		if (!dir.empty() && (nvrtcVersion(&major, &minor) == NVRTC_SUCCESS))
		{
#if defined(_WIN32)
			const std::string builtins = "nvrtc-builtins64_" + std::to_string(major) +
				std::to_string(minor) + ".dll";
#else
			const std::string builtins = "libnvrtc-builtins.so." + std::to_string(major) + "." +
				std::to_string(minor);
#endif
			std::string ignored;
			Open(dir + kSeparator + builtins, &ignored);
		}
		state = 1;
		return true;
#endif
	}
}
