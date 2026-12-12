// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// Which backends this build has, which one the entry points use, and how one
// is chosen when nobody said.

#include "runtime/Backend.h"

#include <algorithm>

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

	bool HasActiveBackend()
	{
		return sg_active != nullptr;
	}

	std::vector<int> DeviceOrder(const std::vector<DeviceInfo>& devices)
	{
		std::vector<int> order;
		for (int i = 0; i < (int)devices.size(); ++i)
			order.push_back(i);
		std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
			return devices[a].totalMemory > devices[b].totalMemory;
		});
		return order;
	}

	static std::string DeviceCount(size_t count)
	{
		return std::to_string(count) + (count == 1 ? " device" : " devices");
	}

	Backend* InitFirstUsable(Backend* only, int device, std::string* reasons)
	{
		std::vector<Backend*> candidates;
		if (only != nullptr)
			candidates.push_back(only);
		else
			candidates = AllBackends();

		for (Backend* backend : candidates)
		{
			std::string detail;
			if (!backend->available(&detail))
			{
				*reasons += std::string("\n  ") + backend->name() + ": " + detail;
				continue;
			}
			const std::vector<DeviceInfo> devices = backend->devices();
			std::vector<int> order;
			if (device < 0)
				order = DeviceOrder(devices);
			else if (device < (int)devices.size())
				order.push_back(device);
			else
			{
				*reasons += std::string("\n  ") + backend->name() + ": there is no device " +
					std::to_string(device) + ", this backend sees " + DeviceCount(devices.size());
				continue;
			}
			if (order.empty())
				*reasons += std::string("\n  ") + backend->name() + ": no device";
			for (int index : order)
			{
				const Status status = backend->init(index);
				if (status.ok())
				{
					SetActiveBackend(*backend);
					return backend;
				}
				*reasons += std::string("\n  ") + backend->name() + " device " + std::to_string(index) +
					": " + status.name + " (" + backend->codeLabel() + " " + std::to_string(status.code) + ")";
			}
		}
		return nullptr;
	}
}
