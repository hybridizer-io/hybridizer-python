// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The Metal backend where there is no Metal: off Apple platforms it has a
// dialect -- processfunction(f, target="metal") works anywhere -- and says
// it is unavailable for everything else. MetalBackend.mm is the real one.

#include "backends/metal/MetalDialect.h"

#include "runtime/Backend.h"

namespace hybpy
{
	static const char* const kNotHere = "Metal is Apple's: this is not macOS";

	class MetalUnavailable : public Backend
	{
		static Status Unavailable()
		{
			Status s;
			s.kind = Status::Unavailable;
			s.code = -1;
			s.name = kNotHere;
			return s;
		}

	public:
		const char* name() const override { return "metal"; }
		const char* codeLabel() const override { return "Metal error"; }
		const TargetDialect* dialect() const override { return MetalDialect(); }
		const TargetDialect* dialectFor(RealFormat real) const override { return MetalDialect(real); }

		bool available(std::string* detail) override
		{
			*detail = kNotHere;
			return false;
		}
		std::vector<DeviceInfo> devices() override { return std::vector<DeviceInfo>(); }
		Status init(int) override { return Unavailable(); }
		int device() const override { return -1; }
		uint64_t contextId() override { return 0; }
		void compile(const std::string&, const std::map<std::string, std::string>&,
			const std::vector<std::string>&, std::string* intermediate, std::string* log) override
		{
			intermediate->clear();
			*log = kNotHere;
		}
		void link(const std::string&, std::string* image, std::string* infolog, std::string* errorlog) override
		{
			image->clear();
			infolog->clear();
			*errorlog = kNotHere;
		}
		Status loadModule(const void*, Module** out) override { *out = nullptr; return Unavailable(); }
		void unloadModule(Module*) override {}
		Status kernel(Module*, const char*, Kernel** out) override { *out = nullptr; return Unavailable(); }
		Status functionPointer(Module*, const char*, void**) override { return Unavailable(); }
		Status alloc(size_t, devptr* out) override { *out = 0; return Unavailable(); }
		void release(devptr) override {}
		Status toDevice(devptr, const void*, size_t) override { return Unavailable(); }
		Status toHost(void*, devptr, size_t) override { return Unavailable(); }
		Status memoryInfo(size_t* freeBytes, size_t* totalBytes) override
		{
			*freeBytes = *totalBytes = 0;
			return Unavailable();
		}
		devptr mapHost(void*, size_t) override { return 0; }
		void unmapHost(void*) override {}
		Status launch(Kernel*, const unsigned[3], const unsigned[3], unsigned, void*, void**) override
		{
			return Unavailable();
		}
		Status synchronize() override { return Unavailable(); }
		int takeRaised(Module*) override { return 0; }
	};

	Backend& MetalBackendInstance()
	{
		static MetalUnavailable instance;
		return instance;
	}
}
