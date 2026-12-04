// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#include "nvrtc.h" // runtime compilation of C++
#include <cuda.h> // cuda driver 

#include "CUDAJIT.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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
	CUdevice dev;
	int major = 0, minor = 0;
	if ((::cuCtxGetDevice(&dev) != CUDA_SUCCESS) ||
		(::cuDeviceGetAttribute(&major,
			CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS) ||
		(::cuDeviceGetAttribute(&minor,
			CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) ||
		(major <= 0))
		// No context yet, or a driver that would not say. NVRTC's default is
		// what it has always been, and a wrong guess here would be worse.
		return std::string();

	int want = major * 10 + minor;

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 11020)
	// nvrtcGetSupportedArchs arrived in 11.2. Without it, ask for the device's
	// own and let a compile failure say so, which is the older behaviour for a
	// card the toolkit has never heard of.
	int count = 0;
	if ((::nvrtcGetNumSupportedArchs(&count) == NVRTC_SUCCESS) && (count > 0))
	{
		std::vector<int> archs((size_t)count, 0);
		if (::nvrtcGetSupportedArchs(&archs[0]) == NVRTC_SUCCESS)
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
#endif

	return "--gpu-architecture=compute_" + std::to_string(want);
}

std::pair<std::string, std::string> GeneratePTX(std::string cuda, std::map<std::string, std::string> headers,
	const std::vector<std::string>& defines)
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
	nvres = ::nvrtcCreateProgram(&prog, cuda.c_str(), "jitted.cu", (int)headers.size(), contents, names);

	// A vector rather than an array, because the architecture is a string
	// built at run time and the option is left out entirely when there is no
	// context to ask.
	std::vector<const char*> opts;
	opts.push_back("--std=c++14");
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11040
	// hybpython.cuh is full of MSVC #pragma region/endregion markers.
	// NVRTC warns on each one (diagnostic 161); that is ~5kB of noise in
	// front of whatever actually went wrong. --diag-suppress is only
	// documented from CUDA 11.4 on, and NVRTC rejects an option it does
	// not know outright, so an older toolkit keeps the noise instead.
	opts.push_back("--diag-suppress=161");
#endif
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

	nvres = ::nvrtcCompileProgram(prog, (int)(opts.size()), &opts[0]);

	// Careful with the sizes here: a failed compile leaves ptxSize at zero,
	// and nvrtcGetPTXSize does not touch it on error, so neither buffer can
	// be assumed to come back null-terminated.
	std::string resPtx;
	std::string resLog;
	{
		size_t logSize = 0;
		if (::nvrtcGetProgramLogSize(prog, &logSize) == NVRTC_SUCCESS && logSize > 1)
		{
			resLog.resize(logSize);
			if (::nvrtcGetProgramLog(prog, &resLog[0]) != NVRTC_SUCCESS)
				resLog.clear();
			else
				resLog.resize(::strlen(resLog.c_str()));
		}

		size_t ptxSize = 0;
		if (nvres == NVRTC_SUCCESS &&
			::nvrtcGetPTXSize(prog, &ptxSize) == NVRTC_SUCCESS && ptxSize > 1)
		{
			resPtx.resize(ptxSize);
			if (::nvrtcGetPTX(prog, &resPtx[0]) != NVRTC_SUCCESS)
				resPtx.clear();
			else
				resPtx.resize(::strlen(resPtx.c_str()));
		}

		::nvrtcDestroyProgram(&prog);
	}

	if (nvres != NVRTC_SUCCESS)
	{
		// The caller decides a compile failed by getting no PTX back, so the
		// reason has to travel in the log.
		resPtx.clear();
		resLog.insert(0, std::string("nvrtc: ") + ::nvrtcGetErrorString(nvres) + "\n");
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
std::pair<std::string, std::string> GenerateModule(std::string ptx, std::string* cubin)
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
					? " -- call hybridcuda.initcuda() first" : "");
		if (lState != nullptr)
			::cuLinkDestroy(lState);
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
void* MapData(void* source, size_t nbytes)
{
	const CUresult reg = cuMemHostRegister(source, nbytes, CU_MEMHOSTREGISTER_DEVICEMAP);
	if ((reg != CUDA_SUCCESS) && (reg != CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED))
		return nullptr;
	CUdeviceptr ptr = 0;
	if (CUDA_SUCCESS != cuMemHostGetDevicePointer(&ptr, source, 0))
		return nullptr;
	return (void*)ptr;
}

void UnMapData(void* source)
{
	cuMemHostUnregister(source);
}