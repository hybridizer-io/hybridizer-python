// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The HIP backend: its dialect, the HIP runtime and hiprtc behind
// runtime/Backend.h. With HipApi.{h,cpp}, the only files of the extension that
// name either. Both are loaded at run time, on first use.

#include "backends/hip/HipApi.h"

#include "runtime/Backend.h"
#include "backends/CLibraryNames.h"
#include "core/TargetDialect.h"

#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace hiprt;

namespace hybpy
{
	// What a user's name is renamed for (transcoder/ReservedNames.h), beyond
	// what every target reserves: the C library's names and the vector types,
	// which HIP's runtime declares, and what its prelude
	// (hybpython.hip.h) defines besides the names every prelude has.
	static const char* const kHipReserved[] = {
		HYBPY_C_LIBRARY_RESERVED,
		"hybpython_raised", "hybpy_longlong_as_double", "hybpy_double_as_longlong",
		nullptr,
	};

	// What the transcoder writes for HIP: CUDA's spellings, which HIP takes
	// as they are, under HIP's name.
	static const TargetDialect kHipDialect = {
		"hip",
		"#include <hybpython.cuh>\n",
		"__device__",
		"extern \"C\" \n",
		"__global__ void",
		"__shared__",
		kHipReserved,
	};

	static hipModule_t AsHip(Module* m) { return reinterpret_cast<hipModule_t>(m); }
	static hipFunction_t AsHip(Kernel* k) { return reinterpret_cast<hipFunction_t>(k); }

	// The runtime, loaded on first use. False, with `s` saying what was looked
	// for and where, when it is not on this machine.
	static bool Runtime(Status* s)
	{
		std::string why;
		if (LoadHip(&why))
			return true;
		s->kind = Status::Unavailable;
		s->code = -1;
		s->name = why;
		return false;
	}

	class HipBackend : public Backend
	{
		bool _initialised = false;
		int _device = -1;

		static Status Check(hipError_t e)
		{
			Status s;
			if (e == hipSuccess)
				return s;
			s.code = (int)e;
			const char* name = hipGetErrorName(e);
			s.name = (name != nullptr) ? name : "unknown error";
			switch (e)
			{
			case hipErrorNotInitialized:
			case hipErrorInvalidContext:
				s.kind = Status::NoContext;
				break;
			case hipErrorInvalidValue:
				s.kind = Status::InvalidValue;
				break;
			case hipErrorIllegalAddress:
			case hipErrorLaunchFailure:
				s.kind = Status::Trapped;
				break;
			default:
				s.kind = Status::Failed;
				break;
			}
			return s;
		}

		// A device's name and architecture ("gfx1200"); empty where its
		// properties could not be read.
		static void DeviceNames(int device, std::string* name, std::string* arch)
		{
			std::vector<char> prop(kDevicePropBytes, 0);
			if (hipGetDevicePropertiesR0600(prop.data(), device) != hipSuccess)
				return;
			*name = std::string(prop.data(), ::strnlen(prop.data(), 256));
			const char* gcn = prop.data() + kGcnArchNameOffset;
			if (::strncmp(gcn, "gfx", 3) == 0)
				*arch = std::string(gcn, ::strnlen(gcn, 256));
		}

		static std::string GcnArch(int device)
		{
			std::string name, arch;
			DeviceNames(device, &name, &arch);
			return arch;
		}

	public:
		const char* name() const override { return "hip"; }
		const char* codeLabel() const override { return "hipError_t"; }
		const TargetDialect* dialect() const override { return &kHipDialect; }
		bool intermediateIsText() const override { return false; }

		bool available(std::string* detail) override
		{
			Status runtime;
			if (!Runtime(&runtime))
			{
				*detail = runtime.name;
				return false;
			}
			std::string why;
			if (!LoadHiprtc(&why))
			{
				*detail = why;
				return false;
			}
			int count = 0;
			if ((hipInit(0) != hipSuccess) || (hipGetDeviceCount(&count) != hipSuccess) || (count == 0))
			{
				*detail = "no AMD GPU is visible to this process";
				return false;
			}
			int version = 0, major = 0, minor = 0;
			hipRuntimeGetVersion(&version);
			hiprtcVersion(&major, &minor);
			const std::string arch = GcnArch(0);
			*detail = "HIP runtime " + std::to_string(version / 10000000) + "." +
				std::to_string((version / 100000) % 100) + ", hiprtc " + std::to_string(major) + "." +
				std::to_string(minor) + (arch.empty() ? std::string() : ", " + arch);
			return true;
		}

		std::vector<DeviceInfo> devices() override
		{
			std::vector<DeviceInfo> found;
			Status s;
			int count = 0;
			if (!Runtime(&s) || (hipInit(0) != hipSuccess) || (hipGetDeviceCount(&count) != hipSuccess))
				return found;
			for (int i = 0; i < count; ++i)
			{
				DeviceInfo info;
				DeviceNames(i, &info.name, &info.arch);
				hipDeviceTotalMem(&info.totalMemory, i);
				found.push_back(info);
			}
			return found;
		}

		int device() const override { return _device; }

		Status init(int device) override
		{
			Status s;
			if (!Runtime(&s))
				return s;
			s = Check(hipInit(0));
			int count = 0;
			if (s.ok())
			{
				s = Check(hipGetDeviceCount(&count));
				if (s.ok() && (count == 0))
					s = Check(hipErrorNoDevice);
			}
			if (s.ok() && ((device < 0) || (device >= count)))
			{
				s = Check(hipErrorInvalidValue);
				s.name = "there is no device " + std::to_string(device) + ", HIP sees " +
					std::to_string(count) + (count == 1 ? " device" : " devices");
			}
			if (s.ok())
				s = Check(hipSetDevice(device));
			if (s.ok())
			{
				_initialised = true;
				_device = device;
			}
			return s;
		}

		// HIP works in each device's primary context, which a second init does
		// not replace: a module stays usable for the life of the process, on
		// the device it was loaded on.
		uint64_t contextId() override
		{
			return _initialised ? 1 + (uint64_t)_device : 0;
		}

		void compile(const std::string& source, const std::map<std::string, std::string>& headers,
			const std::vector<std::string>& defines, std::string* intermediate, std::string* log) override
		{
			intermediate->clear();
			log->clear();
			std::string why;
			if (!LoadHiprtc(&why))
			{
				*log = why;
				return;
			}
			std::vector<const char*> names, contents;
			for (const auto& h : headers)
			{
				names.push_back(h.first.c_str());
				contents.push_back(h.second.c_str());
			}
			hiprtcProgram prog = nullptr;
			hiprtcResult r = hiprtcCreateProgram(&prog, source.c_str(), "jitted.cu", (int)headers.size(),
				contents.data(), names.data());
			if (r != HIPRTC_SUCCESS)
			{
				*log = std::string("hiprtc: ") + hiprtcGetErrorString(r);
				return;
			}

			std::vector<std::string> owned;
			owned.push_back("-std=c++14");
			// hybpython.core.h is full of MSVC #pragma region markers.
			owned.push_back("-Wno-unknown-pragmas");
			Status runtime;
			if (Runtime(&runtime))
			{
				const std::string arch = GcnArch(_device < 0 ? 0 : _device);
				if (!arch.empty())
					owned.push_back("--offload-arch=" + arch);
			}
			for (const std::string& d : defines)
				owned.push_back("-D" + d);
			std::vector<const char*> opts;
			for (const std::string& o : owned)
				opts.push_back(o.c_str());

			r = hiprtcCompileProgram(prog, (int)opts.size(), opts.data());

			size_t logSize = 0;
			if ((hiprtcGetProgramLogSize(prog, &logSize) == HIPRTC_SUCCESS) && (logSize > 1))
			{
				log->resize(logSize);
				if (hiprtcGetProgramLog(prog, &(*log)[0]) != HIPRTC_SUCCESS)
					log->clear();
				else
					log->resize(::strlen(log->c_str()));
			}
			size_t codeSize = 0;
			if ((r == HIPRTC_SUCCESS) && (hiprtcGetCodeSize(prog, &codeSize) == HIPRTC_SUCCESS) && (codeSize > 0))
			{
				intermediate->resize(codeSize);
				if (hiprtcGetCode(prog, &(*intermediate)[0]) != HIPRTC_SUCCESS)
					intermediate->clear();
			}
			hiprtcDestroyProgram(&prog);
			if (r != HIPRTC_SUCCESS)
			{
				intermediate->clear();
				log->insert(0, std::string("hiprtc: ") + hiprtcGetErrorString(r) + "\n");
			}
		}

		// hiprtc already produced the code object the runtime loads.
		void link(const std::string& intermediate, std::string* image,
			std::string* infolog, std::string* errorlog) override
		{
			*image = intermediate;
			infolog->clear();
			errorlog->clear();
			if (image->empty())
				*errorlog = "no code object to link";
		}

		Status loadModule(const void* image, Module** out) override
		{
			*out = nullptr;
			Status s;
			if (!Runtime(&s))
				return s;
			hipModule_t module = nullptr;
			s = Check(hipModuleLoadData(&module, image));
			if (s.ok())
				*out = reinterpret_cast<Module*>(module);
			return s;
		}

		void unloadModule(Module* module) override
		{
			Status s;
			if ((module != nullptr) && Runtime(&s))
				hipModuleUnload(AsHip(module));
		}

		Status kernel(Module* module, const char* name, Kernel** out) override
		{
			*out = nullptr;
			Status s;
			if (!Runtime(&s))
				return s;
			hipFunction_t function = nullptr;
			s = Check(hipModuleGetFunction(&function, AsHip(module), name));
			if (s.ok())
				*out = reinterpret_cast<Kernel*>(function);
			return s;
		}

		Status functionPointer(Module* module, const char* symbol, void** out) override
		{
			Status s;
			if (!Runtime(&s))
				return s;
			hipDeviceptr_t address = nullptr;
			size_t bytes = 0;
			s = Check(hipModuleGetGlobal(&address, &bytes, AsHip(module), symbol));
			if (!s.ok())
				return s;
			if (bytes != sizeof(void*))
			{
				s.kind = Status::Failed;
				s.name = "a function argument's symbol is not pointer-sized";
				return s;
			}
			return Check(hipMemcpyDtoH(out, address, bytes));
		}

		Status alloc(size_t bytes, devptr* out) override
		{
			*out = 0;
			Status s;
			if (!Runtime(&s))
				return s;
			void* p = nullptr;
			s = Check(hipMalloc(&p, bytes));
			if (s.ok())
				*out = (devptr)(uintptr_t)p;
			return s;
		}

		void release(devptr p) override
		{
			Status s;
			if (Runtime(&s))
				hipFree((void*)(uintptr_t)p);
		}

		Status toDevice(devptr dst, const void* src, size_t bytes) override
		{
			Status s;
			if (!Runtime(&s))
				return s;
			return Check(hipMemcpyHtoD((hipDeviceptr_t)(uintptr_t)dst, src, bytes));
		}

		Status toHost(void* dst, devptr src, size_t bytes) override
		{
			Status s;
			if (!Runtime(&s))
				return s;
			return Check(hipMemcpyDtoH(dst, (hipDeviceptr_t)(uintptr_t)src, bytes));
		}

		Status memoryInfo(size_t* freeBytes, size_t* totalBytes) override
		{
			Status s;
			if (!Runtime(&s))
				return s;
			return Check(hipMemGetInfo(freeBytes, totalBytes));
		}

		devptr mapHost(void* host, size_t bytes) override
		{
			Status s;
			if (!Runtime(&s))
				return 0;
			const hipError_t reg = hipHostRegister(host, bytes, hipHostRegisterMapped);
			if ((reg != hipSuccess) && (reg != hipErrorHostMemoryAlreadyRegistered))
				return 0;
			void* device = nullptr;
			if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess)
				return 0;
			return (devptr)(uintptr_t)device;
		}

		void unmapHost(void* host) override
		{
			Status s;
			if (Runtime(&s))
				hipHostUnregister(host);
		}

		Status launch(Kernel* kernel, const unsigned grid[3], const unsigned block[3],
			unsigned sharedBytes, void* stream, void** args) override
		{
			Status s;
			if (!Runtime(&s))
				return s;
			return Check(hipModuleLaunchKernel(AsHip(kernel), grid[0], grid[1], grid[2],
				block[0], block[1], block[2], sharedBytes, (hipStream_t)stream, args, nullptr));
		}

		Status synchronize() override
		{
			Status s;
			if (!Runtime(&s))
				return s;
			return Check(hipDeviceSynchronize());
		}

		int takeRaised(Module* module) override
		{
			Status s;
			if (!Runtime(&s))
				return 0;
			int raised = 0;
			hipDeviceptr_t cell = nullptr;
			size_t bytes = 0;
			if ((hipModuleGetGlobal(&cell, &bytes, AsHip(module), "hybpython_raised") == hipSuccess) &&
				(bytes == sizeof(int)))
			{
				if (hipMemcpyDtoH(&raised, cell, sizeof(int)) != hipSuccess)
					raised = 0;
				else if (raised != 0)
				{
					const int none = 0;
					hipMemcpyHtoD(cell, &none, sizeof(int));
				}
			}
			return raised;
		}
	};

	Backend& HipBackendInstance()
	{
		static HipBackend hip;
		return hip;
	}
}
