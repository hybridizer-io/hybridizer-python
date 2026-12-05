// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The Metal prelude of the runtime header: what hybpython.core.h needs that
// Metal spells its own way. Compiled by the Metal compiler for every kernel,
// device only; the backend (Backends/Metal) inlines the includes, since a
// library built from source has no include path.
//
// Metal differs from CUDA in four ways that reach the core:
// - No double. hyb_double emulates IEEE-754 binary64 on 64-bit integers,
//   correctly rounded, and `double` is defined to it below, so the core and
//   the generated code keep writing double. A literal has to be written from
//   its bits (hybpy_f64), since an unsuffixed literal is a float here.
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

#define double hyb_double

#define hyb_inline inline
#define hyb_constant constant
#define hyb_host
#define hyb_device
#define hyb_hd
#define hyb_hd_both
#define HYBRIDIZER_NO_HOST
#define HYBPY_ON_DEVICE 1
#define HYBPY_HAS_ATOMIC_ADD_F64 0

#define hyb_global device
#define hyb_literal constant
#define HYBPY_HAS_TRAP 0
#define HYBPY_HAS_LONG_LONG 0
#define HYBPY_HAS_ATOMIC64 0
#define HYBPY_TRIVIAL_THING 1

#define hybpy_f64(bits, literal) hyb_double::from_bits(bits##UL)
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

// The math functions hyb_double does not have yet, declared and never
// defined: the core names them, and the transcoder refuses math.erf and its
// siblings by name on Metal before a kernel could call one.
hyb_double expm1(hyb_double);
hyb_double log1p(hyb_double);
hyb_double erf(hyb_double);
hyb_double erfc(hyb_double);
hyb_double lgamma(hyb_double);
hyb_double tgamma(hyb_double);
hyb_double asinh(hyb_double);
hyb_double acosh(hyb_double);
hyb_double atanh(hyb_double);
hyb_double remainder(hyb_double, hyb_double);
hyb_double hypot(hyb_double, hyb_double);
