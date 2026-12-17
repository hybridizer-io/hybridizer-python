// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The Metal prelude of the runtime header: what hybpython.core.h needs that
// Metal spells its own way. Compiled by the Metal compiler for every kernel,
// device only; the backend (native/backends/metal) inlines the includes, since a
// library built from source has no include path.
//
// Metal differs from CUDA in four ways that reach the core:
// - No native double. The Python real type, spelled `double` in the core
//   and the generated code, is emulated binary64 by default. In single
//   precision it is native float instead. The transcoder writes literals
//   from the bits for the selected precision.
// - Address spaces. Everything a thing can point at lives in `device` memory
//   (hyb_global), string literals in `constant` (hyb_literal), and a thing
//   has to be trivially copyable to cross from one to the other.
// - No globals and no trap. The cell a raise writes to is a function
//   constant holding its device address, set when the pipeline is built; a
//   TRAP writes a code there too (raised_trap) and returns.
// - No long long, and no 64-bit atomics.
#pragma once

#include <metal_stdlib>
using namespace metal;

#include "hyb_double.metal.h"

#if defined(HYBPY_METAL_SINGLE)
// MSL lacks these math functions. Keep the arithmetic in float where Metal
// supplies the required primitives, and reuse the software routines for the
// special functions with more involved approximations.
inline float expm1(float x)
{
	if (metal::fabs(x) > 0.25f || metal::isnan(x))
		return metal::exp(x) - 1.0f;
	if (x == 0.0f)
		return x;

	// Evaluate the Taylor polynomial through x^7 near zero, where subtracting
	// one from exp(x) would lose significant digits.
	float p = metal::fma(x, 1.0f / 5040.0f, 1.0f / 720.0f);
	p = metal::fma(x, p, 1.0f / 120.0f);
	p = metal::fma(x, p, 1.0f / 24.0f);
	p = metal::fma(x, p, 1.0f / 6.0f);
	p = metal::fma(x, p, 0.5f);
	return metal::fma(x * x, p, x);
}

inline float log1p(float x)
{
	const float sum = 1.0f + x;
	if (sum == 1.0f)
		return x;
	if (sum <= 0.0f || !metal::isfinite(sum))
		return metal::log(sum);

	// Recover the rounding error in 1 + x using FastTwoSum. The larger
	// addend by magnitude is x only for x > 1 in the remaining domain.
	const float error = x > 1.0f ? 1.0f - (sum - x) : x - (sum - 1.0f);
	return metal::log(sum) + error / sum;
}

inline float erf(float x)
{
	return hybpy_software_math::erf(hybpy_software_math::hyb_double(x)).to_float();
}
inline float erfc(float x)
{
	return hybpy_software_math::erfc(hybpy_software_math::hyb_double(x)).to_float();
}
inline float lgamma(float x)
{
	return hybpy_software_math::lgamma(hybpy_software_math::hyb_double(x)).to_float();
}
inline float tgamma(float x)
{
	return hybpy_software_math::tgamma(hybpy_software_math::hyb_double(x)).to_float();
}

// The precise Metal fmod can flush subnormal inputs and outputs. A nonzero
// remainder cannot be subnormal when both operands are multiples of FLT_MIN.
// A binary32 number of magnitude >= 2^-103 has an ULP of at least FLT_MIN.
inline bool hybpy_fmod_may_underflow(float ax, float ay)
{
	return ax < 0x1p-103f || ay < 0x1p-103f;
}

inline float fmod(float x, float y)
{
	if (hybpy_fmod_may_underflow(metal::fabs(x), metal::fabs(y)))
		return hybpy_software_math::fmod(hybpy_software_math::hyb_double(x),
			hybpy_software_math::hyb_double(y)).to_float();
	return metal::fmod(x, y);
}

inline float remainder(float x, float y)
{
	if (metal::isnan(x))
		return x;
	if (metal::isnan(y))
		return y;
	if (metal::isinf(x))
		return as_type<float>(0x7FC00000U);
	if (metal::isinf(y))
		return x;

	const float ax = metal::fabs(x);
	const float ay = metal::fabs(y);
	if (hybpy_fmod_may_underflow(ax, ay))
		return hybpy_software_math::remainder(hybpy_software_math::hyb_double(x),
			hybpy_software_math::hyb_double(y)).to_float();
	const float m = metal::fmod(ax, ay);
	const float complement = ay - m;
	float r = m;
	if (m > complement)
		r = -complement;
	else if (m == complement)
		// Halfway, choose the even quotient without overflowing 2 * ay.
		r = m - 2.0f * metal::fmod(0.5f * (ax - m), ay);
	return metal::copysign(1.0f, x) * r;
}

inline float hypot(float x, float y)
{
	if (metal::isinf(x) || metal::isinf(y))
		return as_type<float>(0x7F800000U);
	if (metal::isnan(x))
		return x;
	if (metal::isnan(y))
		return y;

	const uint ax = as_type<uint>(x) & 0x7FFFFFFFU;
	const uint ay = as_type<uint>(y) & 0x7FFFFFFFU;
	const uint low = metal::min(ax, ay);
	const float high = as_type<float>(metal::max(ax, ay));
	if (low == 0U)
		return high;
	// Use the software route when Metal's float division can flush an input.
	if (low < 0x00800000U)
		return hybpy_software_math::hypot(hybpy_software_math::hyb_double(x),
			hybpy_software_math::hyb_double(y)).to_float();
	const float ratio = as_type<float>(low) / high;
	return high * metal::sqrt(metal::fma(ratio, ratio, 1.0f));
}

#define double float
#define hybpy_f64(bits, literal) (literal)
#else
#define double hyb_double
#define hybpy_f64(bits, literal) hyb_double::from_bits(bits##UL)
#endif

#define hyb_inline inline
#define hyb_constant constant
#define hyb_host
#define hyb_device
#define hyb_hd
#define hyb_hd_both
#define HYBRIDIZER_NO_HOST
#define HYBPY_ON_DEVICE 1
#define HYBPY_HAS_ATOMIC_ADD_F64 0

// MSL 3.2 (macOS 15) wants an address space on every pointer and reference.
#define hyb_global device
#define hyb_local thread
#define hyb_literal constant
#define HYBPY_HAS_TRAP 0
// A single-precision square root, never the emulated double one.
#define HYBPY_SQRTF(x) metal::sqrt(x)
#define HYBPY_HAS_LONG_LONG 0
#define HYBPY_HAS_ATOMIC64 0
#define HYBPY_HAS_FUNCTION_POINTERS 0
#define HYBPY_TRIVIAL_THING 1

#define hybpy_powf metal::pow

// The device address of the cell a raise leaves its code in: the backend
// allocates it once, before anything else, and specializes every pipeline
// with its address (function constant 0). It is the first allocation of the
// process, so its address -- and with it the specialized pipeline Metal
// caches -- is the same from one run to the next.
constant ulong hybpy_error_cell [[function_constant(0)]];

// The first raise wins, as on CUDA. Metal has only the weak compare-and-swap,
// which may fail without another thread having written: retry while the cell
// still reads zero.
inline void hybpy_raise_cas(int code)
{
	device atomic_int* cell = reinterpret_cast<device atomic_int*>(hybpy_error_cell);
	int expected = 0;
	while (!atomic_compare_exchange_weak_explicit(cell, &expected, code,
		memory_order_relaxed, memory_order_relaxed) && expected == 0)
	{
	}
}

// The thread context: Metal's thread indices are kernel parameters, not
// globals, so the entry point gathers them here and passes this to every
// generated function first (decision 2: the core's own functions do not need
// it). The generated code writes CUDA's names, threadIdx.x, which the macros
// below turn into __hyb.threadIdx.x. It also carries the thread's and the block's
// arenas: everything a thing points at has to be in device memory, so shared
// memory, list literals and slices are carved out of one buffer the backend
// binds at index 1, at offsets the transcoder fixed.
struct hyb_thread
{
	uint3 threadIdx, blockIdx, blockDim, gridDim;
	device uchar* thread_arena;
	device uchar* group_arena;
};

// The arena holds every block's part first, then every thread's.
inline hyb_thread hyb_thread_of(uint3 tid, uint3 bid, uint3 bdim, uint3 gdim,
	device uchar* arena, uint thread_bytes, uint group_bytes)
{
	hyb_thread h;
	h.threadIdx = tid;
	h.blockIdx = bid;
	h.blockDim = bdim;
	h.gridDim = gdim;
	const ulong group = bid.x + (ulong)gdim.x * (bid.y + (ulong)gdim.y * bid.z);
	const ulong groups = (ulong)gdim.x * gdim.y * gdim.z;
	const ulong lanes = (ulong)bdim.x * bdim.y * bdim.z;
	const ulong lane = tid.x + (ulong)bdim.x * (tid.y + (ulong)bdim.y * tid.z);
	h.group_arena = arena + group * group_bytes;
	h.thread_arena = arena + groups * group_bytes + (group * lanes + lane) * thread_bytes;
	return h;
}

template <typename T>
inline device T& hybpy_thread_slot(thread const hyb_thread& h, uint offset)
{
	return *(device T*)(h.thread_arena + offset);
}

template <typename T>
inline device T& hybpy_group_slot(thread const hyb_thread& h, uint offset)
{
	return *(device T*)(h.group_arena + offset);
}

// syncthreads(). Shared memory is in device memory here, so the barrier
// orders device memory too.
inline void hybpy_syncthreads()
{
	threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

// CUDA's names, which hybridizer's intrinsics -- and a user's own -- emit.
#define threadIdx (__hyb.threadIdx)
#define blockIdx (__hyb.blockIdx)
#define blockDim (__hyb.blockDim)
#define gridDim (__hyb.gridDim)
#define __syncthreads() hybpy_syncthreads()
#define __threadfence() atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)

// What hybtrap<T> calls; TRAP() itself goes through raise_error. -66 is
// raised_trap in hybpython.core.h.
#define hybpy_trap() hybpy_raise_cas(-66)

// print is refused at transcode on Metal (no os_log before the kernel ends).
#define hybpy_printf(...) ((void)0)

// The atomics the core asks for: the 32-bit ones Metal has. 64-bit cells
// never get here (HYBPY_HAS_ATOMIC64), and narrower ones go through
// hybpy_atomic_cas on the word that holds them.
inline int hybpy_atomic_add(device int* p, int v)
{
	return atomic_fetch_add_explicit((device atomic_int*)p, v, memory_order_relaxed);
}
inline uint hybpy_atomic_add(device uint* p, uint v)
{
	return atomic_fetch_add_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
inline float hybpy_atomic_add(device float* p, float v)
{
	return atomic_fetch_add_explicit((device atomic_float*)p, v, memory_order_relaxed);
}
// CUDA's atomicCAS: answers the value found, which is `expected` when the
// swap happened. The weak exchange can fail spuriously, leaving `expected`
// where it was; only a value that differs is a real failure.
inline uint hybpy_atomic_cas(device uint* p, uint expected, uint desired)
{
	uint found = expected;
	while (!atomic_compare_exchange_weak_explicit((device atomic_uint*)p, &found, desired,
		memory_order_relaxed, memory_order_relaxed))
	{
		if (found != expected)
			return found;
		found = expected;
	}
	return expected;
}
