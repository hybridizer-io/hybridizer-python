// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The HIP prelude of the runtime header: what hybpython.core.h needs that HIP
// spells its own way. Compiled by hiprtc for every kernel, device only.
//
// HIP takes most of CUDA's names as they are -- threadIdx, atomicAdd,
// atomicCAS, __longlong_as_double, __device__ -- so this mirrors
// hybpython.cuda.h; what differs is the trap, the pass test and double
// atomics, which every AMD GPU has.
#pragma once

#ifndef hyb_device
#define hyb_inline __forceinline__
#define hyb_constant __constant__
#define hyb_host
#define hyb_device __device__
#endif

#if defined(__HIPCC_RTC__)
#define HYBRIDIZER_NO_HOST
#endif

#if defined(HYBRIDIZER_NO_HOST)

#define hyb_hd __device__
// hiprtc has no file system either, and keeps its own fixed-width types in a
// namespace of its own, so they are spelled out here as for NVRTC.
typedef long long int int64_t;
typedef unsigned long long int uint64_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef signed char int8_t;
typedef unsigned char uint8_t;

#else

#ifndef hyb_hd
#define hyb_hd __host__ __device__
#endif

#include <cstdint>
#include <cstdio>
#include <cmath>

#endif

// Which pass is compiling: the device one (hiprtc's only pass) or hipcc's
// host pass.
#if defined(__HIP_DEVICE_COMPILE__)
#define HYBPY_ON_DEVICE 1
#else
#define HYBPY_ON_DEVICE 0
#endif

// Every AMD GPU HIP supports has atomicAdd(double*).
#define HYBPY_HAS_ATOMIC_ADD_F64 HYBPY_ON_DEVICE

// The one declaration CUDA marks host and device whatever the pass. clang
// insists that a member template's specialisations carry its declaration's
// target attributes, and those are hyb_hd -- device only under hiprtc.
#define hyb_hd_both hyb_hd

// Ends the wavefront; the device reports the queue aborted.
#define hybpy_trap() __builtin_trap()

#define hybpy_atomic_add atomicAdd
#define hybpy_atomic_cas atomicCAS
#define hybpy_longlong_as_double __longlong_as_double
#define hybpy_double_as_longlong __double_as_longlong
#define hybpy_printf printf

// What the core asks of the target's memory model, and what it may assume.
// One flat address space here, so the three qualifiers are empty: hyb_global
// marks a pointer into memory a kernel's arguments point at (Metal's
// `device`), hyb_local a reference or pointer to a thread's own variables
// (Metal's `thread`), hyb_literal a string literal's storage (`constant`).
#define hyb_global
#define hyb_local
#define hyb_literal
// A real trap, 64-bit integers spelled long long, 64-bit atomics, function
// pointers, and a thing that keeps its hand-written copy (Metal needs it
// trivially copyable).
#define HYBPY_HAS_TRAP 1
// A single-precision square root, never the emulated double one.
#define HYBPY_SQRTF(x) sqrtf(x)
#define HYBPY_HAS_LONG_LONG 1
#define HYBPY_HAS_ATOMIC64 1
#define HYBPY_HAS_FUNCTION_POINTERS 1
#define HYBPY_TRIVIAL_THING 0

// A double constant, by its digits. Metal writes it from its bits instead:
// an unsuffixed literal is a float there.
#define hybpy_f64(bits, literal) literal
#define hybpy_powf ::powf

// The cell a raise in a kernel leaves its code in, found by the launcher with
// hipModuleGetGlobal.
extern "C" { __device__ int hybpython_raised = 0; }

#define hybpy_raise_cas(code) atomicCAS(&hybpython_raised, 0, code)
