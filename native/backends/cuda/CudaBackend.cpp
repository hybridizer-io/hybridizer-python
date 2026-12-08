// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The CUDA backend: the driver API and NVRTC behind runtime/Backend.h. With
// CudaApi.{h,cpp}, the only files of the extension that name either. Both are
// loaded at run time, on first use; nothing here links against them.

#include "backends/cuda/CudaApi.h"

#include "runtime/Backend.h"
#include "backends/CLibraryNames.h"
#include "core/TargetDialect.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace cudrv;

// Which architecture to compile a generated kernel for.
//
// NVRTC was given none, so it used its own default virtual architecture: PTX
// came out `.target sm_52` under CUDA 12.6 and `.target sm_75` under CUDA
// 13.0, on a machine whose only GPU is sm_86. Every kernel this front end has
// ever generated was compiled for a card nobody in the room had, and the
// toolkit decided which one.
//
// The PTX still ran -- the driver JITs it for the real device at load -- so
// nothing failed, and that is why it went unnoticed. What it cost is every
// decision the source makes about the architecture it is being compiled for.
// hybpython.cuh has one: atomicAdd(double*) exists from sm_60, and the
// compare-and-swap loop that stands in for it below sm_60 was therefore the
// one being compiled on an Ampere card. The histogram sample took 279 seconds
// under CUDA 12.6 and 470 milliseconds under CUDA 13.0, for the same kernel on
// the same GPU, which is how this was found.
//
// Asked of the device rather than configured, because there is one right
// answer and the machine knows it. Clamped to what this NVRTC can actually
// emit, so that a GPU newer than the toolkit compiles for the newest
// architecture the toolkit knows instead of failing -- the driver JITs
// forward from there, which is exactly what it was already doing from sm_52.
static std::string TargetArchOption()
{
	std::string nodriver;
	if (!LoadDriver(&nodriver))
		return std::string();
	CUdevice dev;
	int major = 0, minor = 0;
	if ((cuCtxGetDevice(&dev) != CUDA_SUCCESS) ||
		(cuDeviceGetAttribute(&major,
			CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS) ||
		(cuDeviceGetAttribute(&minor,
			CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) ||
		(major <= 0))
		// No context yet, or a driver that would not say. NVRTC's default is
		// what it has always been, and a wrong guess here would be worse.
		return std::string();

	int want = major * 10 + minor;

	// nvrtcGetSupportedArchs arrived in 11.2. Without it, ask for the device's
	// own and let a compile failure say so, which is the older behaviour for a
	// card the toolkit has never heard of.
	int count = 0;
	if ((nvrtcGetNumSupportedArchs != nullptr) && (nvrtcGetSupportedArchs != nullptr) &&
		(nvrtcGetNumSupportedArchs(&count) == NVRTC_SUCCESS) && (count > 0))
	{
		std::vector<int> archs((size_t)count, 0);
		if (nvrtcGetSupportedArchs(&archs[0]) == NVRTC_SUCCESS)
		{
			// The list is ascending. The highest one this device can run, or
			// -- for a device older than anything the toolkit supports, which
			// will not compile either way -- the lowest it offers.
			int best = archs[0];
			for (int k = 0; k < count; ++k)
				if ((archs[k] <= want) && (archs[k] > best))
					best = archs[k];
			if (best > want)
				best = archs[0];
			want = best;
		}
	}

	return "--gpu-architecture=compute_" + std::to_string(want);
}

static std::pair<std::string, std::string> GeneratePTX(const std::string& cuda,
	const std::map<std::string, std::string>& headers, const std::vector<std::string>& defines)
{
	nvrtcResult nvres;

	const char** contents = new const char*[headers.size()];
	const char** names = new const char*[headers.size()];

	int k = 0;
	for (auto iter = headers.begin(); iter != headers.end(); ++iter, ++k)
	{
		names[k] = (*iter).first.c_str();
		contents[k] = (*iter).second.c_str();
	}

	nvrtcProgram prog;
	// Named, so NVRTC diagnostics say "jitted.cu" instead of
	// "default_program".
	nvres = nvrtcCreateProgram(&prog, cuda.c_str(), "jitted.cu", (int)headers.size(), contents, names);

	// A vector rather than an array, because the architecture is a string
	// built at run time and the option is left out entirely when there is no
	// context to ask.
	std::vector<const char*> opts;
	opts.push_back("--std=c++14");
	// hybpython.cuh is full of MSVC #pragma region/endregion markers.
	// NVRTC warns on each one (diagnostic 161); that is ~5kB of noise in
	// front of whatever actually went wrong. --diag-suppress is only
	// documented from CUDA 11.4 on, and NVRTC rejects an option it does
	// not know outright, so an older NVRTC keeps the noise instead.
	int nvmajor = 0, nvminor = 0;
	if ((nvrtcVersion(&nvmajor, &nvminor) == NVRTC_SUCCESS) &&
		((nvmajor > 11) || ((nvmajor == 11) && (nvminor >= 4))))
		opts.push_back("--diag-suppress=161");
	const std::string arch = TargetArchOption();
	if (!arch.empty())
		opts.push_back(arch.c_str());
	// -DNAME for each, which is how a kernel is compiled without the
	// runtime's bounds check.
	std::vector<std::string> defineopts;
	for (const std::string& d : defines)
		defineopts.push_back("-D" + d);
	for (const std::string& d : defineopts)
		opts.push_back(d.c_str());

	nvres = nvrtcCompileProgram(prog, (int)(opts.size()), &opts[0]);

	// Careful with the sizes here: a failed compile leaves ptxSize at zero,
	// and nvrtcGetPTXSize does not touch it on error, so neither buffer can
	// be assumed to come back null-terminated.
	std::string resPtx;
	std::string resLog;
	{
		size_t logSize = 0;
		if (nvrtcGetProgramLogSize(prog, &logSize) == NVRTC_SUCCESS && logSize > 1)
		{
			resLog.resize(logSize);
			if (nvrtcGetProgramLog(prog, &resLog[0]) != NVRTC_SUCCESS)
				resLog.clear();
			else
				resLog.resize(::strlen(resLog.c_str()));
		}

		size_t ptxSize = 0;
		if (nvres == NVRTC_SUCCESS &&
			nvrtcGetPTXSize(prog, &ptxSize) == NVRTC_SUCCESS && ptxSize > 1)
		{
			resPtx.resize(ptxSize);
			if (nvrtcGetPTX(prog, &resPtx[0]) != NVRTC_SUCCESS)
				resPtx.clear();
			else
				resPtx.resize(::strlen(resPtx.c_str()));
		}

		nvrtcDestroyProgram(&prog);
	}

	if (nvres != NVRTC_SUCCESS)
	{
		// The caller decides a compile failed by getting no PTX back, so the
		// reason has to travel in the log.
		resPtx.clear();
		resLog.insert(0, std::string("nvrtc: ") + nvrtcGetErrorString(nvres) + "\n");
	}

	delete[] contents;
	delete[] names;

	return std::pair<std::string, std::string>(resPtx, resLog);
}

#include <vector>

// The image is copied out into `cubin` and the link state destroyed. It used
// to hand back the linker's own buffer and never call cuLinkDestroy, because
// destroying the state frees that buffer -- so every link leaked a linker, and
// with a lambda argument that was every launch. `cubin` comes back empty when
// the link failed, and the second string of the pair says why.
static std::pair<std::string, std::string> GenerateModule(const std::string& ptx, std::string* cubin)
{
	CUresult cures;
	CUlinkState lState = nullptr;
	cubin->clear();
	void *cuOut;
	size_t outSize;

	{
		// from ptxjit
		CUjit_option options[6];
		void *optionVals[6];
		float walltime;
		// cuLinkComplete leaves these untouched when it has nothing to say,
		// and they are read back as C strings below.
		char error_log[8192] = { 0 }, info_log[8192] = { 0 };
		unsigned int logSize = 8192;
		int myErr = 0;

		// Setup linker options
		// Return walltime from JIT compilation
		options[0] = CU_JIT_WALL_TIME;
		optionVals[0] = (void *)&walltime;
		// Pass a buffer for info messages
		options[1] = CU_JIT_INFO_LOG_BUFFER;
		optionVals[1] = (void *)info_log;
		// Pass the size of the info buffer
		options[2] = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;
		optionVals[2] = (void*)(size_t)logSize;
		// Pass a buffer for error message
		options[3] = CU_JIT_ERROR_LOG_BUFFER;
		optionVals[3] = (void *)error_log;
		// Pass the size of the error buffer
		options[4] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
		optionVals[4] = (void *)(size_t)logSize;
		// Make the linker verbose
		options[5] = CU_JIT_LOG_VERBOSE;
		optionVals[5] = (void *)1;

		// No CU_JIT_TARGET on purpose: the driver then compiles for the
		// device attached to the current context. The array used to carry a
		// seventh entry pinning it to CU_TARGET_COMPUTE_50 (Maxwell, 2014),
		// but cuLinkCreate was told the array held six, so that entry never
		// reached the driver. Pinning it would break every newer GPU.

		// Create a pending linker invocation
		cures = cuLinkCreate((unsigned int)(sizeof(options) / sizeof(options[0])),
			options, optionVals, &lState);
		if (cures == CUDA_SUCCESS)
			cures = cuLinkAddData(lState, CU_JIT_INPUT_PTX, (void*)(ptx.c_str()), ptx.size(), "jitted.cu", 0, 0, 0);
		if (cures == CUDA_SUCCESS)
			cures = cuLinkComplete(lState, &cuOut, &outSize);

		if ((cures == CUDA_SUCCESS) && (cuOut != nullptr) && (outSize > 0))
			cubin->assign((const char*)cuOut, outSize);
		else if (error_log[0] == 0)
			// The driver often has nothing to say -- no current context is
			// the usual case -- and an empty report told the reader nothing.
			::snprintf(error_log, sizeof(error_log),
				"the CUDA linker failed with CUresult %d%s", (int)cures,
				(cures == CUDA_ERROR_INVALID_CONTEXT || cures == CUDA_ERROR_NOT_INITIALIZED)
					? " -- call hybridizer.init() first" : "");
		if (lState != nullptr)
			cuLinkDestroy(lState);
		return std::pair<std::string, std::string>(info_log, error_log);
	}
}

// Page-locks a host range and hands back the device address it is mapped at,
// or null.
//
// Both calls used to go unchecked and ptr was returned uninitialised on
// failure, which is a garbage device pointer rather than an error. The caller
// now refuses by name instead.
//
// An already-registered range is not a failure: two arguments can be views of
// the same array, and the second registration of an overlapping range reports
// CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED while the mapping it needs is
// already there. Only the device pointer settles it.
static void* MapData(void* source, size_t nbytes)
{
	const CUresult reg = cuMemHostRegister(source, nbytes, CU_MEMHOSTREGISTER_DEVICEMAP);
	if ((reg != CUDA_SUCCESS) && (reg != CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED))
		return nullptr;
	CUdeviceptr ptr = 0;
	if (CUDA_SUCCESS != cuMemHostGetDevicePointer(&ptr, source, 0))
		return nullptr;
	return (void*)ptr;
}

static void UnMapData(void* source)
{
	cuMemHostUnregister(source);
}
namespace hybpy
{
	// What a user's name is renamed for (transcoder/ReservedNames.h), beyond
	// what every target reserves: the C library's names and the vector types,
	// which CUDA's runtime declares, and what its prelude
	// (hybpython.cuda.h) defines besides the names every prelude has.
	static const char* const kCudaReserved[] = {
		HYBPY_C_LIBRARY_RESERVED,
		"hybpython_raised", "hybpy_longlong_as_double", "hybpy_double_as_longlong",
		nullptr,
	};

	// What the transcoder writes for CUDA. Each string is exactly what the
	// writer used to spell out, spaces included: tests/source/golden_dump.py holds
	// the generated CUDA to the byte.
	static const TargetDialect kCudaDialect = {
		"cuda",
		"#include <hybpython.cuh>\n",
		"__device__",
		"extern \"C\" \n",
		"__global__ void",
		"__shared__",
		kCudaReserved,
	};

	// Opaque to the core: a CUmodule and a CUfunction, cast.
	static CUmodule AsCu(Module* m) { return reinterpret_cast<CUmodule>(m); }
	static CUfunction AsCu(Kernel* k) { return reinterpret_cast<CUfunction>(k); }

	// The driver, loaded on first use. False, with `s` saying what was looked
	// for and where, when it is not on this machine.
	static bool Driver(Status* s)
	{
		std::string why;
		if (LoadDriver(&why))
			return true;
		s->kind = Status::Unavailable;
		s->code = -1;
		s->name = why;
		return false;
	}

	class CudaBackend : public Backend
	{
		// One id per context this backend created, so that a module loaded
		// in one is never used in another: after a second init, whose context
		// sits on top of the first, and on a thread where another is current.
		std::map<CUcontext, uint64_t> _ids;
		uint64_t _lastId = 0;
		int _device = -1;

		static Status Check(CUresult cures)
		{
			Status s;
			if (cures == CUDA_SUCCESS)
				return s;
			s.code = (int)cures;
			const char* name = nullptr;
			if ((cuGetErrorName(cures, &name) != CUDA_SUCCESS) || (name == nullptr))
				name = "unknown error";
			s.name = name;
			switch (cures)
			{
			case CUDA_ERROR_INVALID_CONTEXT:
			case CUDA_ERROR_NOT_INITIALIZED:
				s.kind = Status::NoContext;
				break;
			case CUDA_ERROR_INVALID_VALUE:
				s.kind = Status::InvalidValue;
				break;
			case CUDA_ERROR_LAUNCH_FAILED:
			case CUDA_ERROR_ILLEGAL_INSTRUCTION:
			case CUDA_ERROR_ILLEGAL_ADDRESS:
			case CUDA_ERROR_HARDWARE_STACK_ERROR:
				s.kind = Status::Trapped;
				break;
			default:
				s.kind = Status::Failed;
				break;
			}
			return s;
		}

	public:
		const char* name() const override { return "cuda"; }
		const char* codeLabel() const override { return "CUresult"; }
		const TargetDialect* dialect() const override { return &kCudaDialect; }

		bool available(std::string* detail) override
		{
			Status driver;
			if (!Driver(&driver))
			{
				*detail = driver.name;
				return false;
			}
			std::string why;
			if (!LoadNvrtc(&why))
			{
				*detail = why;
				return false;
			}
			int version = 0, major = 0, minor = 0;
			cuDriverGetVersion(&version);
			nvrtcVersion(&major, &minor);
			*detail = "driver for CUDA " + std::to_string(version / 1000) + "." +
				std::to_string((version % 1000) / 10) + ", NVRTC " + std::to_string(major) + "." +
				std::to_string(minor);
			return true;
		}

		std::vector<DeviceInfo> devices() override
		{
			std::vector<DeviceInfo> found;
			Status unavailable;
			int count = 0;
			if (!Driver(&unavailable) || (cuInit(0) != CUDA_SUCCESS) ||
				(cuDeviceGetCount(&count) != CUDA_SUCCESS))
				return found;
			for (int i = 0; i < count; ++i)
			{
				DeviceInfo info;
				CUdevice dev;
				char name[256] = { 0 };
				int major = 0, minor = 0;
				if (cuDeviceGet(&dev, i) == CUDA_SUCCESS)
				{
					if (cuDeviceGetName(name, (int)sizeof(name) - 1, dev) == CUDA_SUCCESS)
						info.name = name;
					cuDeviceTotalMem(&info.totalMemory, dev);
					if ((cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == CUDA_SUCCESS) &&
						(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) == CUDA_SUCCESS))
						info.arch = "sm_" + std::to_string(major) + std::to_string(minor);
				}
				found.push_back(info);
			}
			return found;
		}

		int device() const override { return _device; }

		Status init(int device) override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			CUresult cures = cuInit(0);
			CUdevice dev;
			CUcontext ctx = nullptr;

			int count = 0;
			if ((cures == CUDA_SUCCESS) && ((cures = cuDeviceGetCount(&count)) == CUDA_SUCCESS) &&
				((device < 0) || (device >= count)))
			{
				Status s = Check(CUDA_ERROR_INVALID_VALUE);
				s.name = "there is no device " + std::to_string(device) + ", CUDA sees " +
					std::to_string(count) + (count == 1 ? " device" : " devices");
				return s;
			}
			if (cures == CUDA_SUCCESS)
				cures = cuDeviceGet(&dev, device);
			if (cures == CUDA_SUCCESS)
			{
				// CUDA 13 renamed cuCtxCreate's implementation to _v4 and gave it a
				// fourth parameter, a CUctxCreateParams* for green contexts.
				// Whichever the driver has; CudaApi.cpp binds one of the two.
				if (cuCtxCreate_v4 != nullptr)
					cures = cuCtxCreate_v4(&ctx, nullptr,
						CU_CTX_MAP_HOST | CU_CTX_SCHED_BLOCKING_SYNC, dev);
				else
					cures = cuCtxCreate_v2(&ctx, CU_CTX_MAP_HOST | CU_CTX_SCHED_BLOCKING_SYNC, dev);
			}
			// Every module loaded so far belongs to the context this one now
			// sits on top of.
			if (cures == CUDA_SUCCESS)
			{
				_ids[ctx] = ++_lastId;
				_device = device;
			}
			return Check(cures);
		}

		uint64_t contextId() override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return 0;
			CUcontext current = nullptr;
			if ((cuCtxGetCurrent(&current) != CUDA_SUCCESS) || (current == nullptr))
				return 0;
			auto found = _ids.find(current);
			return (found == _ids.end()) ? 0 : found->second;
		}

		void compile(const std::string& source, const std::map<std::string, std::string>& headers,
			const std::vector<std::string>& defines, std::string* intermediate, std::string* log) override
		{
			std::string why;
			if (!LoadNvrtc(&why))
			{
				intermediate->clear();
				*log = why;
				return;
			}
			std::pair<std::string, std::string> ptxlog = GeneratePTX(source, headers, defines);
			*intermediate = ptxlog.first;
			*log = ptxlog.second;
		}

		void link(const std::string& intermediate, std::string* image,
			std::string* infolog, std::string* errorlog) override
		{
			Status unavailable;
			if (!Driver(&unavailable))
			{
				image->clear();
				infolog->clear();
				*errorlog = unavailable.name;
				return;
			}
			std::pair<std::string, std::string> logs = GenerateModule(intermediate, image);
			*infolog = logs.first;
			*errorlog = logs.second;
		}

		Status loadModule(const void* image, Module** out) override
		{
			*out = nullptr;
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			CUmodule module = nullptr;
			const Status s = Check(cuModuleLoadData(&module, image));
			*out = s.ok() ? reinterpret_cast<Module*>(module) : nullptr;
			return s;
		}

		void unloadModule(Module* module) override
		{
			Status unavailable;
			if ((module != nullptr) && Driver(&unavailable))
				cuModuleUnload(AsCu(module));
		}

		Status kernel(Module* module, const char* name, Kernel** out) override
		{
			*out = nullptr;
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			CUfunction function = nullptr;
			const Status s = Check(cuModuleGetFunction(&function, AsCu(module), name));
			*out = s.ok() ? reinterpret_cast<Kernel*>(function) : nullptr;
			return s;
		}

		Status functionPointer(Module* module, const char* symbol, void** out) override
		{
			Status s;
			if (!Driver(&s))
				return s;
			CUdeviceptr funcptrdev;
			size_t ptrsize = 0;
			s = Check(cuModuleGetGlobal(&funcptrdev, &ptrsize, AsCu(module), symbol));
			if (!s.ok())
				return s;
			if (ptrsize != sizeof(void*))
			{
				s.kind = Status::Failed;
				s.name = "a function argument's symbol is not pointer-sized";
				return s;
			}
			// this is the pointer to d_func, we want to read from it
			return Check(cuMemcpyDtoH(out, funcptrdev, ptrsize));
		}

		Status alloc(size_t bytes, devptr* out) override
		{
			*out = 0;
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			CUdeviceptr p = 0;
			const Status s = Check(cuMemAlloc(&p, bytes));
			*out = s.ok() ? (devptr)p : 0;
			return s;
		}

		void release(devptr p) override
		{
			Status unavailable;
			if (Driver(&unavailable))
				cuMemFree((CUdeviceptr)p);
		}

		Status toDevice(devptr dst, const void* src, size_t bytes) override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			return Check(cuMemcpyHtoD((CUdeviceptr)dst, src, bytes));
		}

		Status toHost(void* dst, devptr src, size_t bytes) override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			return Check(cuMemcpyDtoH(dst, (CUdeviceptr)src, bytes));
		}

		Status memoryInfo(size_t* freeBytes, size_t* totalBytes) override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			return Check(cuMemGetInfo(freeBytes, totalBytes));
		}

		devptr mapHost(void* host, size_t bytes) override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return 0;
			return (devptr)(uintptr_t)MapData(host, bytes);
		}

		void unmapHost(void* host) override
		{
			Status unavailable;
			if (Driver(&unavailable))
				UnMapData(host);
		}

		Status launch(Kernel* kernel, const unsigned grid[3], const unsigned block[3],
			unsigned sharedBytes, void* stream, void** args) override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			return Check(cuLaunchKernel(AsCu(kernel), grid[0], grid[1], grid[2],
				block[0], block[1], block[2], sharedBytes, (CUstream)stream, args, nullptr));
		}

		Status synchronize() override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return unavailable;
			return Check(cuCtxSynchronize());
		}

		int takeRaised(Module* module) override
		{
			Status unavailable;
			if (!Driver(&unavailable))
				return 0;
			int raised = 0;
			CUdeviceptr cell = 0;
			size_t cellsize = 0;
			if ((cuModuleGetGlobal(&cell, &cellsize, AsCu(module), "hybpython_raised") == CUDA_SUCCESS) &&
				(cellsize == sizeof(int)))
			{
				if (cuMemcpyDtoH(&raised, cell, sizeof(int)) != CUDA_SUCCESS)
					raised = 0;
				else if (raised != 0)
				{
					const int none = 0;
					cuMemcpyHtoD(cell, &none, sizeof(int));
				}
			}
			return raised;
		}
	};

	Backend& CudaBackendInstance()
	{
		static CudaBackend cuda;
		return cuda;
	}
}
