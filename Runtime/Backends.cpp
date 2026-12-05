// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// Which backends this build has, and which one the entry points use.

#include "Backend.h"

namespace hybpy
{
	static Backend* sg_active = nullptr;

	std::vector<Backend*> AllBackends()
	{
		return std::vector<Backend*>{ &CudaBackendInstance(), &HipBackendInstance(), &MetalBackendInstance() };
	}

	Backend* BackendNamed(const std::string& name)
	{
		for (Backend* backend : AllBackends())
			if (name == backend->name())
				return backend;
		return nullptr;
	}

	Backend& ActiveBackend()
	{
		return (sg_active != nullptr) ? *sg_active : CudaBackendInstance();
	}

	void SetActiveBackend(Backend& backend)
	{
		sg_active = &backend;
	}
}
