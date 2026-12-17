// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The CUDA prelude of the runtime header: what hybpython.core.h needs that
// CUDA spells its own way. Compiled by NVRTC for every kernel, and by nvcc,
// host and device, in the offline check (tests/offline_check.cu).
//
// Each primitive is a macro that expands to exactly the tokens the core used
// to spell out, so splitting the header changed no PTX (tests/source/ptx_equiv.py).
#pragma once

#ifndef hyb_device // hybridizer.cuda.cuh may already be included !

#if defined(__CUDACC__)
#ifndef hyb_device
#define hyb_inline __forceinline__ 

#define hyb_constant __constant__
#if defined(HYBRIDIZER_NO_HOST)
#define hyb_host
#define	hyb_device  __device__  
#else
#define hyb_host __host__
#define	hyb_device  __device__   
#endif
#endif
#else
#ifndef hyb_device
#define hyb_inline inline 
#define hyb_device
#define hyb_constant 
#endif
#endif

#if defined(__CUDACC_RTC__)
#define HYBRIDIZER_NO_HOST
#endif

#endif


#if defined(HYBRIDIZER_NO_HOST)

#define hyb_hd __device__
// NVRTC has no file system, so <cstdint> below is unreachable and the
// fixed-width types have to be spelled out here. pyulong is uint64_t, and the
// narrower ones are the cell types of numpy's narrower dtypes -- see np_peek.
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

// Which pass is compiling: the device one (NVRTC's only pass, nvcc's device
// pass) or nvcc's host pass, where a kernel run as ordinary Python is one
// thread and an error is a C++ throw.
#if defined(__CUDA_ARCH__)
#define HYBPY_ON_DEVICE 1
#else
#define HYBPY_ON_DEVICE 0
#endif

// atomicAdd(double*) exists from sm_60; below that the core falls back to a
// compare-and-swap loop on the bit pattern.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
#define HYBPY_HAS_ATOMIC_ADD_F64 1
#else
#define HYBPY_HAS_ATOMIC_ADD_F64 0
#endif

// Host and device whatever the pass, where hyb_hd is device-only under NVRTC.
#define hyb_hd_both __host__ __device__

// Ends the thread. The core follows it with __builtin_unreachable() where a
// [[noreturn]] function needs the compiler told.
#define hybpy_trap() asm("trap;")

#define hybpy_atomic_add atomicAdd
#define hybpy_atomic_cas atomicCAS
#define hybpy_longlong_as_double __longlong_as_double
#define hybpy_double_as_longlong __double_as_longlong
#define hybpy_printf ::printf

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

// The cell a raise in a kernel leaves its code in; raise_error, below, says
// what it is for. The launcher finds it by this name with cuModuleGetGlobal,
// hence extern "C".
//
// It is declared here, at global scope and in both of nvcc's passes, because
// of how nvcc builds a file offline: the device pass (__CUDA_ARCH__ defined)
// finds the variable, and the host pass (__CUDACC__ only) is handed a stub
// that registers it as ::hybpython_raised. Declared inside hybridizer::python
// and for the device pass alone -- which is all NVRTC needs, having one pass
// and no stub -- the host pass had no such name, and under gcc the offline
// build stopped at "'::hybpython_raised' has not been declared". Putting it
// in both passes but leaving it in the namespace is not enough either: the
// stub spells the name from the global scope whatever encloses it.
#if defined(__CUDA_ARCH__) || defined(__CUDACC__)
extern "C" { __device__ int hybpython_raised = 0; }
#endif

// The first raise wins: the launcher reads the cell after the kernel, and the
// code in it says which raise site, or which runtime check, fired.
#define hybpy_raise_cas(code) atomicCAS(&hybpython_raised, 0, code)
