// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

#include <string>

// The IEEE-754 format a kernel computes a Python float in. Python's own is
// binary64, which every backend implements; binary32 is what
// processfunction(precision="single") asks a backend for.
enum class RealFormat
{
	Binary64,
	Binary32,
};

// What the transcoder writes differently for each GPU language: the tokens
// around the Python semantics, which hybpython.core.h holds and every target
// shares. Data, not a class hierarchy -- each field is one place in the
// generated source, and a target is a row of strings.
//
// The transcoder (Python to C++) is shared; each backend owns its row, beside
// the rest of what is specific to its vendor (backends/<vendor>/), and hands
// it over through Backend::dialect(). The transcoder only reads it.
//
// CUDA and HIP fill the first seven fields, with the same spellings under two
// names. The rest are Metal's, and null for the others: their zero is what
// CUDA does.
struct TargetDialect
{
	// "cuda". Written to hc["target"], and the key a per-target intrinsic is
	// looked up by.
	const char* name;

	// The first line of a module, after the banner.
	const char* includeLine;

	// Qualifies every device function, its holder's static call, and the
	// device-side pointer to a lambda.
	const char* deviceQualifier;

	// What precedes the entry point: its linkage, then its qualifier and
	// return type.
	const char* entryLinkage;
	const char* entryQualifier;

	// Qualifies a block's shared-memory array.
	const char* sharedQualifier;

	// The identifiers this target's compiler, its standard headers or its
	// prelude (src/hybridizer/include/hybpython.<target>.h) give a meaning
	// to, beyond those every target shares (CommonReservedNames, below): a name
	// of the user's among them is written under another spelling
	// (transcoder/ReservedNames.h). Ends with a null; null for none.
	const char* const* reserved;

	// --- Metal's -----------------------------------------------------------

	// How a Python float literal is written from its selected IEEE-754 bits:
	// a printf format taking one unsigned long long. Null writes Python's own
	// digits. MSL reads an unsuffixed literal as a float and would round 0.1
	// even in the binary64 variant.
	const char* realFromBits;

	// The thread context: the parameter every generated device function takes
	// first, and the argument a call to one passes for it. Null where the
	// thread indices are globals. A target with a context has no function
	// pointers to kernel code either, since one could not carry it.
	const char* contextParameter;
	const char* contextArgument;

	// An entry point that receives its arguments as one block of bytes, a
	// slot of sizeof(thing) per argument as the launcher marshals them, rather
	// than a parameter each: the parameters it takes instead, and the
	// statement that opens its body, a printf format given the per-thread and
	// per-block arena sizes (two unsigned). Null for one parameter each.
	//
	// Such a target also takes from those arenas, instead of declaring them
	// locally, everything a thing can point at: shared memory, a list
	// literal's cells, a slice's view. It has a single address space for
	// that (device), and its locals are in another.
	const char* blockParameters;
	const char* blockPrologue;

	// The type a local holding a string literal is declared with, null for
	// "const char*": in MSL a literal is in the constant address space.
	const char* stringType;

	// What this target refuses by name -- a builtin ("print") or a function
	// of the math module ("math.erf") -- and why, ending with a null name.
	struct Refusal
	{
		const char* name;
		const char* why;
	};
	const Refusal* refused;

	// --- Every target's ----------------------------------------------------

	// The format a Python float is computed and passed in. Binary32 is a
	// variant a backend chooses to offer (Backend::dialectFor): float64
	// arrays, annotations and shared memory are refused, and the launcher
	// passes floats in four bytes.
	RealFormat real = RealFormat::Binary64;
};

// Why `d` refuses `name`, or null when it does not.
inline const char* RefusedWhy(const TargetDialect* d, const char* name)
{
	if ((d == nullptr) || (d->refused == nullptr))
		return nullptr;
	for (const TargetDialect::Refusal* r = d->refused; r->name != nullptr; ++r)
	{
		const char* a = r->name;
		const char* b = name;
		while ((*a != 0) && (*a == *b)) { ++a; ++b; }
		if ((*a == 0) && (*b == 0))
			return r->why;
	}
	return nullptr;
}

// The identifiers every target gives a meaning to: what C++ does, what the
// runtime header shared by all of them (hybpython.core.h, and the names each
// prelude defines alike) does, and what the transcoder writes without a
// qualifier. Only names a Python program can bind: Python's own keywords
// (`class`, `return`, `and`...) never reach the transcoder as identifiers.
// A target adds its own in TargetDialect::reserved. Ends with a null.
//
// Directive: no name here or in a target's list may be `tid`, `bid`, `bdim`,
// `gdim` or begin with `list_`, `tuple_`, `slice_` or `unpack_`: renamed, it
// would be spelled like one of the generated code's own names (__hyb_tid,
// __hyb_list_<line>_<n>...).
inline const char* const* CommonReservedNames()
{
	static const char* const names[] = {
		// C++20's keywords, the ones Python does not have. A local called `new`
		// or `template` used to reach the compiler as `double new = ...`.
		"alignas", "alignof", "asm", "auto", "bool", "case", "catch", "char",
		"char8_t", "char16_t", "char32_t", "concept", "const", "consteval",
		"constexpr", "constinit", "const_cast", "co_await", "co_return",
		"co_yield", "decltype", "default", "delete", "do", "double",
		"dynamic_cast", "enum", "explicit", "export", "extern", "false", "float",
		"friend", "goto", "inline", "int", "long", "mutable", "namespace", "new",
		"noexcept", "nullptr", "operator", "private", "protected", "public",
		"register", "reinterpret_cast", "requires", "short", "signed", "sizeof",
		"static", "static_assert", "static_cast", "struct", "switch", "template",
		"this", "thread_local", "throw", "true", "typedef", "typeid", "typename",
		"union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t",
		// Its alternative tokens (`and`, `or` and `not` are Python's too).
		"and_eq", "bitand", "bitor", "compl", "not_eq", "or_eq", "xor", "xor_eq",
		// The program's own entry point; no other function may be called so.
		"main",
		// C's keywords that clang accepts in C++ as well: Metal's compiler is
		// clang, and so is hiprtc.
		"_Alignas", "_Alignof", "_Generic", "_Noreturn", "_Nonnull", "_Nullable",
		"_Static_assert",
		// The runtime header's: `hybpython` is a macro (for hybridizer::python),
		// so are these, defined by each prelude alike, and the generated code
		// writes the rest unqualified -- a local of the same name hides them,
		// and a kernel of the same name redeclares them.
		"hybridizer", "hybpython", "return_t", "threadIdx", "blockIdx", "blockDim", "gridDim",
		"hyb_inline", "hyb_constant", "hyb_host", "hyb_device", "hyb_hd",
		"hyb_hd_both", "hyb_global", "hyb_local", "hyb_literal",
		"HYBRIDIZER_NO_HOST", "HYBPY_ON_DEVICE", "HYBPY_HAS_ATOMIC_ADD_F64",
		"HYBPY_HAS_TRAP", "HYBPY_HAS_LONG_LONG", "HYBPY_HAS_ATOMIC64",
		"HYBPY_HAS_FUNCTION_POINTERS", "HYBPY_TRIVIAL_THING", "hybpy_f64",
		"hybpy_powf", "hybpy_trap", "hybpy_printf", "hybpy_raise_cas",
		"hybpy_atomic_add", "hybpy_atomic_cas", "PYTHON_VERSION_MAJOR",
		"PYTHON_VERSION_MINOR", "HYB_NP_REAL_DTYPES", "HYB_NP_INT_DTYPES",
		"int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t",
		"uint32_t", "uint64_t",
		// The builtins the transcoder maps itself (Transcoder::IsBuiltinFunc,
		// and range): a parameter or a local called `max` was read as the builtin.
		"abs", "complex", "len", "max", "min", "pow", "print", "round", "range",
		nullptr,
	};
	return names;
}

// Whether `name` means something else to `d`'s compiler than the user's
// variable or function: one of CommonReservedNames() or of d->reserved.
inline bool IsReservedName(const TargetDialect* d, const char* name)
{
	auto in = [name](const char* const* list) {
		for (; (list != nullptr) && (*list != nullptr); ++list)
		{
			const char* a = *list;
			const char* b = name;
			while ((*a != 0) && (*a == *b)) { ++a; ++b; }
			if ((*a == 0) && (*b == 0))
				return true;
		}
		return false;
	};
	return in(CommonReservedNames()) || ((d != nullptr) && in(d->reserved));
}

