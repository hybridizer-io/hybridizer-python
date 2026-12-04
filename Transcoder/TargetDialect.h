// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

#include <string>

// What the transcoder writes differently for each GPU language: the tokens
// around the Python semantics, which hybpython.core.h holds and every target
// shares. Data, not a class hierarchy -- each field is one place in the
// generated source, and a target is a row of strings.
//
// Only the fields CUDA needs today are here. HIP will reuse CUDA's spellings
// with its own name; Metal will need more (a thread context passed to device
// functions, an argument block for the entry point, see
// docs/plan-backends.md), and those fields arrive with it, shaped by what it
// actually needs.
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
};

// The dialect of a target, or nullptr for a name this build does not know.
const TargetDialect* DialectNamed(const std::string& name);

// CUDA: what processfunction targets when nothing says otherwise.
const TargetDialect* DefaultDialect();

// "cuda", or "cuda, hip" -- for the message that refuses an unknown target.
std::string KnownDialectNames();
