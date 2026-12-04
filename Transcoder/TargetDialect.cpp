// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#include "TargetDialect.h"

// Each string is exactly what the writer used to spell out, spaces included:
// tests/golden_dump.py holds the generated CUDA to the byte.
static const TargetDialect kCuda = {
	"cuda",
	"#include <hybpython.cuh>\n",
	"__device__",
	"extern \"C\" \n",
	"__global__ void",
	"__shared__",
};

static const TargetDialect* const kDialects[] = { &kCuda };

const TargetDialect* DialectNamed(const std::string& name)
{
	for (const TargetDialect* d : kDialects)
		if (name == d->name)
			return d;
	return nullptr;
}

const TargetDialect* DefaultDialect()
{
	return &kCuda;
}

std::string KnownDialectNames()
{
	std::string names;
	for (const TargetDialect* d : kDialects)
	{
		if (!names.empty())
			names += ", ";
		names += d->name;
	}
	return names;
}
