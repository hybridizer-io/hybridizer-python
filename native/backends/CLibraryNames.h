// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// The names the C library gives a meaning to, which the device runtimes of
// CUDA and HIP declare as well (NVRTC's and hiprtc's builtin headers carry
// <climits>, <cfloat>, <cmath>, <cstdint> and the C math functions), and the
// names of their builtin vector types and variables. Spliced into those two
// backends' TargetDialect::reserved, ahead of their own; Metal's list is its
// own, measured on its compiler.
//
// Why each kind matters:
// - an object-like macro used as a local or a parameter is expanded where it
//   is declared. Most expansions do not compile, but a parenthesised one
//   does where the variable's type is a class (hybpython::thing, a complex,
//   Metal's hyb_double): `hybpython::thing INT_MIN = n;` is
//   `hybpython::thing (-2147483647 - 1) = n;`, a temporary assigned to, and
//   every read of the variable then reads the macro. Measured on Metal, whose
//   INT_MIN, UINT_MAX, CHAR_MIN, FLT_MIN_EXP... gave wrong results without a
//   diagnostic;
// - a function declared with C linkage cannot be overloaded by a kernel,
//   which is extern "C" too: a kernel called `sqrt` or `printf`;
// - a kernel called like a type or a builtin variable (`int2`, `dim3`,
//   `warpSize`) redeclares it as something else.
//
// Not measured here, where there is neither a CUDA nor a HIP device: these
// come from the C standard's headers and the vendors' documented builtins,
// and a name renamed without need costs nothing but the generated name.
// tests/gpu/reserved_names.py --all-names tries each position on the device.
#define HYBPY_C_LIBRARY_RESERVED \
	/* <cstddef>, <cstdlib>, <cstdio> */ \
	"NULL", "offsetof", "EXIT_SUCCESS", "EXIT_FAILURE", "RAND_MAX", "EOF", \
	/* <climits> */ \
	"CHAR_BIT", "SCHAR_MIN", "SCHAR_MAX", "UCHAR_MAX", "CHAR_MIN", "CHAR_MAX", \
	"MB_LEN_MAX", "SHRT_MIN", "SHRT_MAX", "USHRT_MAX", "INT_MIN", "INT_MAX", \
	"UINT_MAX", "LONG_MIN", "LONG_MAX", "ULONG_MAX", "LLONG_MIN", "LLONG_MAX", \
	"ULLONG_MAX", \
	/* <cfloat> */ \
	"FLT_RADIX", "DECIMAL_DIG", "FLT_EVAL_METHOD", "FLT_ROUNDS", \
	"FLT_MANT_DIG", "FLT_DIG", "FLT_MIN_EXP", "FLT_MIN_10_EXP", "FLT_MAX_EXP", \
	"FLT_MAX_10_EXP", "FLT_MAX", "FLT_EPSILON", "FLT_MIN", "FLT_TRUE_MIN", \
	"FLT_DECIMAL_DIG", "FLT_HAS_SUBNORM", \
	"DBL_MANT_DIG", "DBL_DIG", "DBL_MIN_EXP", "DBL_MIN_10_EXP", "DBL_MAX_EXP", \
	"DBL_MAX_10_EXP", "DBL_MAX", "DBL_EPSILON", "DBL_MIN", "DBL_TRUE_MIN", \
	"DBL_DECIMAL_DIG", "DBL_HAS_SUBNORM", \
	"LDBL_MANT_DIG", "LDBL_DIG", "LDBL_MIN_EXP", "LDBL_MIN_10_EXP", "LDBL_MAX_EXP", \
	"LDBL_MAX_10_EXP", "LDBL_MAX", "LDBL_EPSILON", "LDBL_MIN", "LDBL_TRUE_MIN", \
	"LDBL_DECIMAL_DIG", "LDBL_HAS_SUBNORM", \
	/* <cmath>, and the POSIX constants its implementations define */ \
	"HUGE_VAL", "HUGE_VALF", "HUGE_VALL", "INFINITY", "NAN", "FP_INFINITE", \
	"FP_NAN", "FP_NORMAL", "FP_SUBNORMAL", "FP_ZERO", "FP_FAST_FMA", \
	"FP_FAST_FMAF", "FP_FAST_FMAL", "FP_ILOGB0", "FP_ILOGBNAN", "MATH_ERRNO", \
	"MATH_ERREXCEPT", "math_errhandling", "M_E", "M_LOG2E", "M_LOG10E", "M_LN2", \
	"M_LN10", "M_PI", "M_PI_2", "M_PI_4", "M_1_PI", "M_2_PI", "M_2_SQRTPI", \
	"M_SQRT2", "M_SQRT1_2", \
	/* <cstdint> */ \
	"INT8_MIN", "INT16_MIN", "INT32_MIN", "INT64_MIN", "INT8_MAX", "INT16_MAX", \
	"INT32_MAX", "INT64_MAX", "UINT8_MAX", "UINT16_MAX", "UINT32_MAX", \
	"UINT64_MAX", "INTPTR_MIN", "INTPTR_MAX", "UINTPTR_MAX", "INTMAX_MIN", \
	"INTMAX_MAX", "UINTMAX_MAX", "PTRDIFF_MIN", "PTRDIFF_MAX", "SIZE_MAX", \
	"INT8_C", "INT16_C", "INT32_C", "INT64_C", "UINT8_C", "UINT16_C", \
	"UINT32_C", "UINT64_C", "INTMAX_C", "UINTMAX_C", \
	"size_t", "ptrdiff_t", "intptr_t", "uintptr_t", "intmax_t", "uintmax_t", \
	/* The C functions of the device runtime: <cmath>, double and float */ \
	"acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt", "ceil", \
	"copysign", "cos", "cosh", "erf", "erfc", "exp", "exp2", "expm1", "fabs", \
	"fdim", "floor", "fma", "fmax", "fmin", "fmod", "frexp", "hypot", "ilogb", \
	"ldexp", "lgamma", "llrint", "llround", "log", "log10", "log1p", "log2", \
	"logb", "lrint", "lround", "modf", "nan", "nearbyint", "nextafter", \
	"remainder", "remquo", "rint", "scalbln", "scalbn", "sin", "sinh", "sqrt", \
	"tan", "tanh", "tgamma", "trunc", \
	"acosf", "acoshf", "asinf", "asinhf", "atanf", "atan2f", "atanhf", "cbrtf", \
	"ceilf", "copysignf", "cosf", "coshf", "erff", "erfcf", "expf", "exp2f", \
	"expm1f", "fabsf", "fdimf", "floorf", "fmaf", "fmaxf", "fminf", "fmodf", \
	"frexpf", "hypotf", "ilogbf", "ldexpf", "lgammaf", "llrintf", "llroundf", \
	"logf", "log10f", "log1pf", "log2f", "logbf", "lrintf", "lroundf", "modff", \
	"nanf", "nearbyintf", "nextafterf", "remainderf", "remquof", "rintf", \
	"roundf", "scalblnf", "scalbnf", "sinf", "sinhf", "sqrtf", "tanf", "tanhf", \
	"tgammaf", "truncf", \
	/* ... and the rest of their C library */ \
	"labs", "llabs", "malloc", "free", "calloc", "realloc", "memcpy", "memset", \
	"memcmp", "printf", "clock", \
	/* The vector types and builtin variables CUDA defines and HIP copies */ \
	"char1", "char2", "char3", "char4", "uchar1", "uchar2", "uchar3", "uchar4", \
	"short1", "short2", "short3", "short4", "ushort1", "ushort2", "ushort3", \
	"ushort4", "int1", "int2", "int3", "int4", "uint1", "uint2", "uint3", "uint4", \
	"long1", "long2", "long3", "long4", "ulong1", "ulong2", "ulong3", "ulong4", \
	"longlong1", "longlong2", "longlong3", "longlong4", "ulonglong1", \
	"ulonglong2", "ulonglong3", "ulonglong4", "float1", "float2", "float3", \
	"float4", "double1", "double2", "double3", "double4", "dim3", "warpSize"
