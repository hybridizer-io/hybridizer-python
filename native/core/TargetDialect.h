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
// CUDA and HIP fill the first six fields, with the same spellings under two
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

