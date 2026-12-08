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

	// What a user's name is renamed for (transcoder/ReservedNames.h), beyond
	// what every target reserves. Measured, not listed from the
	// specification: each name was tried as the kernel's name, a parameter,
	// a local and a local lambda against the Metal compiler of macOS 27, and
	// these are the ones that did not compile or, for the macros marked so,
	// compiled to a wrong result.
	static const char* const kMetalReserved[] = {
		// MSL's keywords: function and address-space qualifiers, and the
		// arithmetic types C++ does not have.
		"kernel", "vertex", "fragment", "device", "constant", "thread",
		"threadgroup", "threadgroup_imageblock", "ray_data", "object_data",
		"half", "bfloat",
		// Types and namespaces declared at global scope, which a kernel of the
		// same name redeclares; as_type, which the single-precision literals
		// are written with.
		"uchar", "ushort", "uint", "ulong", "size_t", "ptrdiff_t", "simd",
		"metal", "as_type",
		"bool2", "bool3", "bool4", "char2", "char3", "char4", "uchar2", "uchar3",
		"uchar4", "short2", "short3", "short4", "ushort2", "ushort3", "ushort4",
		"int2", "int3", "int4", "uint2", "uint3", "uint4", "long2", "long3",
		"long4", "ulong2", "ulong3", "ulong4", "half2", "half3", "half4",
		"float2", "float3", "float4", "bfloat2", "bfloat3", "bfloat4",
		"packed_char2", "packed_char3", "packed_char4", "packed_uchar2",
		"packed_uchar3", "packed_uchar4", "packed_short2", "packed_short3",
		"packed_short4", "packed_ushort2", "packed_ushort3", "packed_ushort4",
		"packed_int2", "packed_int3", "packed_int4", "packed_uint2",
		"packed_uint3", "packed_uint4", "packed_half2", "packed_half3",
		"packed_half4", "packed_float2", "packed_float3", "packed_float4",
		// The macros of <metal_stdlib>. Those of a limit wrapped in
		// parentheses -- INT_MIN, UINT_MAX, CHAR_MIN, SHRT_MIN, FLT_MIN_EXP,
		// FP_ILOGB0... -- compiled, as a temporary of the local's class type
		// assigned to, and the kernel then read the macro's value instead of
		// the variable's: a wrong result and no diagnostic.
		"is_function_constant_defined", "BFLT_DECIMAL_DIG", "BFLT_DIG",
		"BFLT_EPSILON", "BFLT_MANT_DIG", "BFLT_MAX", "BFLT_MAX_10_EXP",
		"BFLT_MAX_EXP", "BFLT_MIN", "BFLT_MIN_10_EXP", "BFLT_MIN_EXP",
		"BFLT_RADIX", "CHAR_BIT", "CHAR_MAX", "CHAR_MIN", "FLT_DECIMAL_DIG",
		"FLT_DIG", "FLT_EPSILON", "FLT_MANT_DIG", "FLT_MAX", "FLT_MAX_10_EXP",
		"FLT_MAX_EXP", "FLT_MIN", "FLT_MIN_10_EXP", "FLT_MIN_EXP", "FLT_RADIX",
		"FP_ILOGB0", "FP_ILOGBNAN", "HALF_DECIMAL_DIG", "HALF_DIG",
		"HALF_EPSILON", "HALF_MANT_DIG", "HALF_MAX", "HALF_MAX_10_EXP",
		"HALF_MAX_EXP", "HALF_MIN", "HALF_MIN_10_EXP", "HALF_MIN_EXP",
		"HALF_RADIX", "HUGE_VALBF", "HUGE_VALF", "HUGE_VALH", "INFINITY",
		"INT_MAX", "INT_MIN", "LONG_MAX", "LONG_MIN", "MAXBFLOAT", "MAXFLOAT",
		"MAXHALF", "METAL_ALIGN", "METAL_ARG_UNIFORM", "METAL_ASM", "METAL_CONST",
		"METAL_CONSTEXPR_SINCE_MTL_400", "METAL_CONSTEXPR_SINCE_MTL_410",
		"METAL_CONST_ARG", "METAL_DEPRECATED", "METAL_ENABLE_IF",
		"METAL_EXPLICIT", "METAL_FUNC", "METAL_IMPLICIT", "METAL_INTERNAL",
		"METAL_MAYBE_UNDEF", "METAL_NON_NULL_RETURN", "METAL_NOTHROW",
		"METAL_OS_LOG_FORMAT", "METAL_PURE", "METAL_RELAXED_ORDER",
		"METAL_UNAVAILABLE", "METAL_VALID_LEVEL_ARG", "METAL_VALID_LOD_ARG",
		"METAL_VALID_RENDER_TARGET", "METAL_ZERO_ARG", "M_1_PI_BF", "M_1_PI_F",
		"M_1_PI_H", "M_2_PI_BF", "M_2_PI_F", "M_2_PI_H", "M_2_SQRTPI_BF",
		"M_2_SQRTPI_F", "M_2_SQRTPI_H", "M_E_BF", "M_E_F", "M_E_H", "M_LN10_BF",
		"M_LN10_F", "M_LN10_H", "M_LN2_BF", "M_LN2_F", "M_LN2_H", "M_LOG10E_BF",
		"M_LOG10E_F", "M_LOG10E_H", "M_LOG2E_BF", "M_LOG2E_F", "M_LOG2E_H",
		"M_PI_2_BF", "M_PI_2_F", "M_PI_2_H", "M_PI_4_BF", "M_PI_4_F", "M_PI_4_H",
		"M_PI_BF", "M_PI_F", "M_PI_H", "M_SQRT1_2_BF", "M_SQRT1_2_F",
		"M_SQRT1_2_H", "M_SQRT2_BF", "M_SQRT2_F", "M_SQRT2_H", "NAN", "SCHAR_MAX",
		"SCHAR_MIN", "SHRT_MAX", "SHRT_MIN", "UCHAR_MAX", "UINT_MAX", "ULONG_MAX",
		"USHRT_MAX",
		// The prelude's (hybpython.metal.h, hyb_double.metal.h).
		"hyb_double", "hyb_thread", "hybpy_error_cell", "HYBD_SIGN", "HYBD_EXP",
		"HYBD_FRAC", "HYBD_PACK", "HYBD_DEFAULT_NAN", "HYBD_ONE", "HYBD_TWO",
		"HYBPY_METAL_SINGLE", "hybpy_software_math",
		nullptr,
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
		kMetalReserved,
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
