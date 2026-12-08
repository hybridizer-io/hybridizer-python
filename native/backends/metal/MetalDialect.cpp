// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The Metal dialect: what the shared transcoder writes differently for the
// Metal Shading Language. The prelude (src/hybridizer/include/hybpython.metal.h)
// defines every name this row uses.

#include "backends/metal/MetalDialect.h"

#include "core/TargetDialect.h"

namespace hybpy
{
	// Refused by name rather than by the Metal compiler later.
	static const TargetDialect::Refusal kMetalRefused[] = {
		{ "print", "a Metal kernel has no console in this version" },
		{ "recursion", "MSL has no recursive calls" },
		{ nullptr, nullptr },
	};

	static const TargetDialect kMetalDialect = {
		"metal",
		"#include <hybpython.cuh>\n",
		// Device functions are plain functions; the entry point is a kernel.
		"",
		"",
		"kernel void",
		// No qualifier: shared memory comes from the block's arena.
		nullptr,
		"hyb_double::from_bits(0x%016llXUL)",
		"thread const hyb_thread& __hyb",
		"__hyb",
		"hyb_global const uchar* __hybargs [[buffer(0)]] , hyb_global uchar* __hybarena [[buffer(1)]] , "
		"uint3 __hyb_tid [[thread_position_in_threadgroup]] , uint3 __hyb_bid [[threadgroup_position_in_grid]] , "
		"uint3 __hyb_bdim [[threads_per_threadgroup]] , uint3 __hyb_gdim [[threadgroups_per_grid]]",
		"const hyb_thread __hyb = hyb_thread_of(__hyb_tid, __hyb_bid, __hyb_bdim, __hyb_gdim, __hybarena, %uu, %uu) ;",
		"hyb_literal const char*",
		kMetalRefused,
	};

	const TargetDialect* MetalDialect(RealFormat real)
	{
		static const TargetDialect single = [] {
			TargetDialect dialect = kMetalDialect;
			dialect.includeLine = "#define HYBPY_METAL_SINGLE 1\n#include <hybpython.cuh>\n";
			dialect.realFromBits = "as_type<float>(0x%08llXU)";
			dialect.real = RealFormat::Binary32;
			return dialect;
		}();
		return (real == RealFormat::Binary32) ? &single : &kMetalDialect;
	}
}
