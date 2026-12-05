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

#define hybpy_thread_x() threadIdx.x
#define hybpy_block_x() blockIdx.x
#define hybpy_block_dim_x() blockDim.x
#define hybpy_grid_dim_x() gridDim.x

// Ends the wavefront; the device reports the queue aborted.
#define hybpy_trap() __builtin_trap()

#define hybpy_atomic_add atomicAdd
#define hybpy_atomic_cas atomicCAS
#define hybpy_longlong_as_double __longlong_as_double
#define hybpy_double_as_longlong __double_as_longlong
#define hybpy_printf printf

// The cell a raise in a kernel leaves its code in, found by the launcher with
// hipModuleGetGlobal.
extern "C" { __device__ int hybpython_raised = 0; }

#define hybpy_raise_cas(code) atomicCAS(&hybpython_raised, 0, code)
