// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The Metal backend: Apple GPUs, behind runtime/Backend.h. Objective-C++,
// built on macOS only (MetalUnavailable.cpp stands in elsewhere), with ARC.
//
// Derived from Hybridizer's own Metal runtime (hyb_metal_rt.cpp, relicensed
// MIT for this), with what the Python extension needs and nothing else: one
// device, one queue, launches that the caller waits for. What it keeps:
// - device pointers are GPU addresses of MTLBuffers in shared storage, so the
//   marshaller stores them in descriptors and lists as it does for CUDA;
// - every allocation is in a registry, by address, and in a residency set,
//   since a kernel reaches buffers through pointers no encoder is told about;
// - arrays="map" wraps the host pages in a buffer with no copy, the unified
//   memory doing what CUDA's page-locked mapping does.
// What it adds: a synchronous compile that returns the compiler's log, and a
// pipeline specialized with the error cell's address (function constant 0,
// see hybpython.metal.h).
//
// A module is the generated source with the runtime headers inlined: Metal
// compiles source, and caches what it compiled, so loading the same source
// again costs about a millisecond and no cache of ours is needed.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backends/metal/MetalDialect.h"

#include "runtime/Backend.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace hybpy
{
	namespace
	{
		// Apple Silicon's page: the unit a host range is mapped by.
		const uintptr_t kPage = 16384;

		// The slot each kernel argument has in the argument block: the
		// launcher marshals every argument into a thing.
		const size_t kSlot = 24;

		struct Allocation
		{
			id<MTLBuffer> buffer;
			size_t length;
		};

		struct MetalKernel;

		struct MetalModule
		{
			id<MTLLibrary> library;
			// From the entry point's "hybridizer launch" comment.
			int arguments = 0;
			unsigned threadArena = 0;
			unsigned groupArena = 0;
			std::map<std::string, MetalKernel*> kernels;
		};

		struct MetalKernel
		{
			id<MTLComputePipelineState> pipeline;
			MetalModule* module;
		};

		Status Failure(Status::Kind kind, const std::string& what)
		{
			Status s;
			s.kind = kind;
			s.code = -1;
			s.name = what;
			return s;
		}

		std::string Describe(NSError* error)
		{
			if (error == nil)
				return std::string();
			NSString* text = error.localizedDescription;
			return (text != nil) ? std::string(text.UTF8String) : std::string("unknown error");
		}

		// #include "name" replaced by the header of that name, once each, the
		// way the CUDA and HIP compilers resolve them against the list they
		// are handed. Metal compiles source with no include path.
		void Inline(const std::string& text, const std::map<std::string, std::string>& headers,
			std::map<std::string, bool>& done, std::string& out)
		{
			size_t at = 0;
			while (at < text.size())
			{
				size_t end = text.find('\n', at);
				if (end == std::string::npos)
					end = text.size();
				const std::string line = text.substr(at, end - at);
				size_t p = line.find_first_not_of(" \t");
				std::string name;
				if ((p != std::string::npos) && (line.compare(p, 8, "#include") == 0))
				{
					const size_t open = line.find_first_of("\"<", p + 8);
					const size_t close = (open == std::string::npos) ? std::string::npos
						: line.find_first_of("\">", open + 1);
					if (close != std::string::npos)
						name = line.substr(open + 1, close - open - 1);
				}
				auto found = name.empty() ? headers.end() : headers.find(name);
				if ((p != std::string::npos) && (line.compare(p, 12, "#pragma once") == 0))
				{
					// Each header is inlined once already, and in one file
					// the compiler warns about every one of these.
				}
				else if (found != headers.end())
				{
					if (!done[name])
					{
						done[name] = true;
						Inline(found->second, headers, done, out);
					}
				}
				else
					out.append(line);
				out.push_back('\n');
				at = end + 1;
			}
		}

		bool ParseLaunch(const char* source, MetalModule* m)
		{
			const char* mark = ::strstr(source, "// hybridizer launch: ");
			if (mark == nullptr)
				return false;
			return ::sscanf(mark, "// hybridizer launch: arguments %d thread-arena %u group-arena %u",
				&m->arguments, &m->threadArena, &m->groupArena) == 3;
		}
	}

	class MetalBackend : public Backend
	{
		id<MTLDevice> _device = nil;
		id<MTLCommandQueue> _queue = nil;
		id<MTLResidencySet> _resident = nil;
		bool _residentChanged = false;
		// The cell a raising thread writes to, allocated first (see
		// hybpython.metal.h), and its address, which every pipeline is
		// specialized with.
		id<MTLBuffer> _errorCell = nil;
		uint64_t _errorAddress = 0;
		// The arenas of the last launch, grown as needed; a placeholder bound
		// when a kernel needs none.
		id<MTLBuffer> _arena = nil;
		id<MTLCommandBuffer> _inflight = nil;
		std::map<uint64_t, Allocation> _allocations;          // by GPU address
		std::multimap<uintptr_t, uint64_t> _mapped;           // host address -> allocation

		MTLCompileOptions* Options()
		{
			MTLCompileOptions* options = [MTLCompileOptions new];
			options.languageVersion = MTLLanguageVersion3_2;
			// IEEE semantics for float32 arrays: the default is fast math,
			// which reassociates and flushes subnormals. hyb_double is
			// integer arithmetic and does not care.
			options.mathMode = MTLMathModeSafe;
			options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
			return options;
		}

		void Track(id<MTLBuffer> buffer, size_t length)
		{
			_allocations[buffer.gpuAddress] = Allocation{ buffer, length };
			[_resident addAllocation:buffer];
			_residentChanged = true;
		}

		void Untrack(uint64_t address)
		{
			auto found = _allocations.find(address);
			if (found == _allocations.end())
				return;
			[_resident removeAllocation:found->second.buffer];
			_residentChanged = true;
			_allocations.erase(found);
		}

		// The allocation holding [p, p + bytes), and the offset of p in it.
		Allocation* Holding(devptr p, size_t bytes, size_t* offset)
		{
			auto it = _allocations.upper_bound(p);
			if (it == _allocations.begin())
				return nullptr;
			--it;
			if (p + bytes > it->first + it->second.length)
				return nullptr;
			*offset = (size_t)(p - it->first);
			return &it->second;
		}

		Status Ready()
		{
			if (_device == nil)
				return Failure(Status::NoContext, "Metal is not initialised: call hybridizer.init(\"metal\")");
			return Status();
		}

	public:
		const char* name() const override { return "metal"; }
		const char* codeLabel() const override { return "Metal error"; }
		const TargetDialect* dialect() const override { return MetalDialect(); }
		const TargetDialect* dialectFor(RealFormat real) const override { return MetalDialect(real); }

		bool available(std::string* detail) override
		{
			@autoreleasepool
			{
				id<MTLDevice> device = MTLCreateSystemDefaultDevice();
				if (device == nil)
				{
					*detail = "no Metal device is visible to this process";
					return false;
				}
				if (![device supportsFamily:MTLGPUFamilyApple7])
				{
					*detail = std::string(device.name.UTF8String) + " is not an Apple Silicon GPU (Apple7 family or later)";
					return false;
				}
				NSOperatingSystemVersion v = [NSProcessInfo processInfo].operatingSystemVersion;
				*detail = std::string(device.name.UTF8String) + ", Metal 3.2, macOS " +
					std::to_string(v.majorVersion) + "." + std::to_string(v.minorVersion);
				return true;
			}
		}

		// Apple Silicon has one GPU, which Metal's default device is.
		std::vector<DeviceInfo> devices() override
		{
			std::vector<DeviceInfo> found;
			@autoreleasepool
			{
				id<MTLDevice> device = MTLCreateSystemDefaultDevice();
				if (device != nil)
				{
					DeviceInfo info;
					info.name = device.name.UTF8String;
					info.totalMemory = (size_t)device.recommendedMaxWorkingSetSize;
					info.arch = [device supportsFamily:MTLGPUFamilyApple7] ? "apple7+" : "";
					found.push_back(info);
				}
			}
			return found;
		}

		int device() const override { return _device != nil ? 0 : -1; }

		Status init(int index) override
		{
			if (index != 0)
				return Failure(Status::InvalidValue, "there is no device " + std::to_string(index) +
					", Metal sees 1 device");
			if (_device != nil)
				return Status();
			@autoreleasepool
			{
				id<MTLDevice> device = MTLCreateSystemDefaultDevice();
				if (device == nil)
					return Failure(Status::Unavailable, "no Metal device is visible to this process");
				if (![device supportsFamily:MTLGPUFamilyApple7])
					return Failure(Status::Unavailable, std::string(device.name.UTF8String) +
						" is not an Apple Silicon GPU (Apple7 family or later)");
				NSError* error = nil;
				MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
				rd.initialCapacity = 64;
				id<MTLResidencySet> resident = [device newResidencySetWithDescriptor:rd error:&error];
				if (resident == nil)
					return Failure(Status::Failed, "could not create a residency set: " + Describe(error));
				id<MTLCommandQueue> queue = [device newCommandQueue];
				if (queue == nil)
					return Failure(Status::Failed, "could not create a command queue");
				[queue addResidencySet:resident];
				// First, so that its address is the same from one process to
				// the next and Metal's cache of specialized pipelines holds.
				id<MTLBuffer> cell = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
				id<MTLBuffer> arena = [device newBufferWithLength:16 options:MTLResourceStorageModePrivate];
				if ((cell == nil) || (arena == nil))
					return Failure(Status::Failed, "could not allocate the error cell");
				::memset(cell.contents, 0, 16);
				[resident addAllocation:cell];
				[resident commit];
				_device = device;
				_queue = queue;
				_resident = resident;
				_errorCell = cell;
				_errorAddress = cell.gpuAddress;
				_arena = arena;
				return Status();
			}
		}

		// One device and its libraries, valid for the life of the process.
		uint64_t contextId() override
		{
			return (_device != nil) ? 1 : 0;
		}

		void compile(const std::string& source, const std::map<std::string, std::string>& headers,
			const std::vector<std::string>& defines, std::string* intermediate, std::string* log) override
		{
			intermediate->clear();
			log->clear();
			if (_device == nil)
			{
				*log = "Metal is not initialised: call hybridizer.init(\"metal\")";
				return;
			}
			std::string full;
			for (const std::string& d : defines)
				full += "#define " + d + "\n";
			std::map<std::string, bool> done;
			Inline(source, headers, done, full);

			@autoreleasepool
			{
				NSError* error = nil;
				NSString* text = [[NSString alloc] initWithBytes:full.data() length:full.size()
					encoding:NSUTF8StringEncoding];
				id<MTLLibrary> library = (text == nil) ? nil
					: [_device newLibraryWithSource:text options:Options() error:&error];
				*log = Describe(error);
				if (library != nil)
					*intermediate = full;
				else if (log->empty())
					*log = "the Metal compiler refused the source and said nothing";
			}
		}

		// The intermediate form is the source itself: Metal compiles it when
		// the module is loaded, from its cache when it has seen it before.
		void link(const std::string& intermediate, std::string* image,
			std::string* infolog, std::string* errorlog) override
		{
			*image = intermediate;
			infolog->clear();
			errorlog->clear();
			if (image->empty())
				*errorlog = "no Metal source to link";
		}

		Status loadModule(const void* image, Module** out) override
		{
			*out = nullptr;
			Status s = Ready();
			if (!s.ok())
				return s;
			const char* source = (const char*)image;
			@autoreleasepool
			{
				NSError* error = nil;
				id<MTLLibrary> library = [_device newLibraryWithSource:@(source) options:Options() error:&error];
				if (library == nil)
					return Failure(Status::Failed, "the Metal compiler refused the module: " + Describe(error));
				MetalModule* m = new MetalModule();
				m->library = library;
				if (!ParseLaunch(source, m))
				{
					delete m;
					return Failure(Status::Failed, "the module has no entry point written for Metal");
				}
				*out = reinterpret_cast<Module*>(m);
				return Status();
			}
		}

		void unloadModule(Module* module) override
		{
			MetalModule* m = reinterpret_cast<MetalModule*>(module);
			if (m == nullptr)
				return;
			for (auto& k : m->kernels)
				delete k.second;
			delete m;
		}

		Status kernel(Module* module, const char* name, Kernel** out) override
		{
			*out = nullptr;
			Status s = Ready();
			if (!s.ok())
				return s;
			MetalModule* m = reinterpret_cast<MetalModule*>(module);
			auto found = m->kernels.find(name);
			if (found != m->kernels.end())
			{
				*out = reinterpret_cast<Kernel*>(found->second);
				return s;
			}
			@autoreleasepool
			{
				MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
				uint64_t cell = _errorAddress;
				[constants setConstantValue:&cell type:MTLDataTypeULong atIndex:0];
				NSError* error = nil;
				id<MTLFunction> function = [m->library newFunctionWithName:@(name) constantValues:constants error:&error];
				if (function == nil)
					return Failure(Status::Failed, std::string("no kernel ") + name + " in the module: " + Describe(error));
				id<MTLComputePipelineState> pipeline = [_device newComputePipelineStateWithFunction:function error:&error];
				if (pipeline == nil)
					return Failure(Status::Failed, std::string("no pipeline for ") + name + ": " + Describe(error));
				MetalKernel* k = new MetalKernel();
				k->pipeline = pipeline;
				k->module = m;
				m->kernels[name] = k;
				*out = reinterpret_cast<Kernel*>(k);
				return Status();
			}
		}

		Status functionPointer(Module*, const char*, void**) override
		{
			return Failure(Status::Failed, "Metal has no function pointers: a lambda cannot be passed to a kernel");
		}

		Status alloc(size_t bytes, devptr* out) override
		{
			*out = 0;
			Status s = Ready();
			if (!s.ok())
				return s;
			if (bytes > _device.maxBufferLength)
				return Failure(Status::InvalidValue, "larger than the largest Metal buffer");
			// Shared storage reads as zeros when it is new.
			id<MTLBuffer> buffer = [_device newBufferWithLength:(bytes ? bytes : 1)
				options:MTLResourceStorageModeShared];
			if (buffer == nil)
				return Failure(Status::Failed, "out of memory: could not allocate " + std::to_string(bytes) + " bytes");
			Track(buffer, bytes ? bytes : 1);
			*out = buffer.gpuAddress;
			return s;
		}

		void release(devptr p) override
		{
			Untrack(p);
		}

		// The launch was waited for, so nothing on the GPU is using these
		// buffers: the shared storage is read and written in place.
		Status toDevice(devptr dst, const void* src, size_t bytes) override
		{
			size_t offset = 0;
			Allocation* a = Holding(dst, bytes, &offset);
			if (a == nullptr)
				return Failure(Status::InvalidValue, "a copy to an address no Metal buffer holds");
			::memcpy((char*)a->buffer.contents + offset, src, bytes);
			return Status();
		}

		Status toHost(void* dst, devptr src, size_t bytes) override
		{
			size_t offset = 0;
			Allocation* a = Holding(src, bytes, &offset);
			if (a == nullptr)
				return Failure(Status::InvalidValue, "a copy from an address no Metal buffer holds");
			::memcpy(dst, (const char*)a->buffer.contents + offset, bytes);
			return Status();
		}

		// What Metal says the GPU can use without hurting performance, and
		// what this process has allocated of it: the memory is the system's,
		// shared with the CPU, so there is no device total as such.
		Status memoryInfo(size_t* freeBytes, size_t* totalBytes) override
		{
			*freeBytes = *totalBytes = 0;
			Status s = Ready();
			if (!s.ok())
				return s;
			const uint64_t total = _device.recommendedMaxWorkingSetSize;
			const uint64_t used = _device.currentAllocatedSize;
			*totalBytes = (size_t)total;
			*freeBytes = (size_t)(used < total ? total - used : 0);
			return s;
		}

		// The pages holding the range, wrapped in a buffer with no copy: the
		// GPU reads and writes the host's memory in place. Two ranges on one
		// page are two buffers over it, which Metal allows.
		devptr mapHost(void* host, size_t bytes) override
		{
			if ((_device == nil) || (host == nullptr))
				return 0;
			const uintptr_t first = (uintptr_t)host & ~(kPage - 1);
			const uintptr_t last = ((uintptr_t)host + (bytes ? bytes : 1) + kPage - 1) & ~(kPage - 1);
			id<MTLBuffer> buffer = [_device newBufferWithBytesNoCopy:(void*)first length:(NSUInteger)(last - first)
				options:MTLResourceStorageModeShared deallocator:nil];
			if (buffer == nil)
				return 0;
			Track(buffer, (size_t)(last - first));
			_mapped.insert(std::make_pair((uintptr_t)host, (uint64_t)buffer.gpuAddress));
			return buffer.gpuAddress + ((uintptr_t)host - first);
		}

		void unmapHost(void* host) override
		{
			auto found = _mapped.find((uintptr_t)host);
			if (found == _mapped.end())
				return;
			Untrack(found->second);
			_mapped.erase(found);
		}

		Status launch(Kernel* kernel, const unsigned grid[3], const unsigned block[3],
			unsigned sharedBytes, void* stream, void** args) override
		{
			Status s = Ready();
			if (!s.ok())
				return s;
			MetalKernel* k = reinterpret_cast<MetalKernel*>(kernel);
			const MetalModule* m = k->module;
			const NSUInteger lanes = (NSUInteger)block[0] * block[1] * block[2];
			if ((lanes == 0) || (grid[0] == 0) || (grid[1] == 0) || (grid[2] == 0))
				return Failure(Status::InvalidValue, "a grid or a block with no thread");
			if (lanes > k->pipeline.maxTotalThreadsPerThreadgroup)
				return Failure(Status::InvalidValue, "a block of " + std::to_string(lanes) +
					" threads, where this kernel's pipeline takes at most " +
					std::to_string(k->pipeline.maxTotalThreadsPerThreadgroup));

			@autoreleasepool
			{
				// The argument block: each argument in its slot, as marshalled.
				std::vector<unsigned char> arguments((size_t)(m->arguments > 0 ? m->arguments : 1) * kSlot, 0);
				for (int a = 0; a < m->arguments; ++a)
					::memcpy(&arguments[(size_t)a * kSlot], args[a], kSlot);

				// The arenas: every block's part, then every thread's.
				const uint64_t groups = (uint64_t)grid[0] * grid[1] * grid[2];
				const uint64_t arena = groups * m->groupArena + groups * lanes * m->threadArena;
				if (arena > _arena.length)
				{
					if (arena > _device.maxBufferLength)
						return Failure(Status::InvalidValue, "the kernel's list literals, slices and shared "
							"memory need " + std::to_string(arena) + " bytes for this grid, more than a Metal buffer holds");
					id<MTLBuffer> bigger = [_device newBufferWithLength:(NSUInteger)arena
						options:MTLResourceStorageModePrivate];
					if (bigger == nil)
						return Failure(Status::Failed, "out of memory for the kernel's arenas");
					_arena = bigger;
				}

				if (_residentChanged)
				{
					[_resident commit];
					_residentChanged = false;
				}

				id<MTLCommandBuffer> cb = [_queue commandBuffer];
				id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
				[encoder setComputePipelineState:k->pipeline];
				if (arguments.size() <= 4096)
					[encoder setBytes:arguments.data() length:arguments.size() atIndex:0];
				else
				{
					id<MTLBuffer> block0 = [_device newBufferWithBytes:arguments.data() length:arguments.size()
						options:MTLResourceStorageModeShared];
					if (block0 == nil)
					{
						[encoder endEncoding];
						return Failure(Status::Failed, "could not allocate the argument block");
					}
					[encoder setBuffer:block0 offset:0 atIndex:0];
				}
				[encoder setBuffer:_arena offset:0 atIndex:1];
				[encoder dispatchThreadgroups:MTLSizeMake(grid[0], grid[1], grid[2])
					threadsPerThreadgroup:MTLSizeMake(block[0], block[1], block[2])];
				[encoder endEncoding];
				[cb commit];
				_inflight = cb;
			}
			return s;
		}

		Status synchronize() override
		{
			Status s = Ready();
			if (!s.ok() || (_inflight == nil))
				return s;
			id<MTLCommandBuffer> cb = _inflight;
			_inflight = nil;
			[cb waitUntilCompleted];
			if (cb.status == MTLCommandBufferStatusError)
			{
				s = Failure(Status::Failed, "the kernel failed: " + Describe(cb.error));
				s.code = (int)cb.error.code;
			}
			return s;
		}

		// The cell is the process's, not the module's: launches are waited
		// for one at a time, so what is in it is the last launch's.
		int takeRaised(Module*) override
		{
			if (_errorCell == nil)
				return 0;
			int* cell = (int*)_errorCell.contents;
			const int code = cell[0];
			cell[0] = 0;
			return code;
		}
	};

	Backend& MetalBackendInstance()
	{
		static MetalBackend instance;
		return instance;
	}
}
