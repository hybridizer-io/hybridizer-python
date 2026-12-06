// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

struct TargetDialect;

namespace hybpy
{
	// What the transcoder writes for Metal. Defined on every platform, so that
	// processfunction(f, target="metal") and the golden record of the Metal
	// source work where there is no Metal to run it.
	const TargetDialect* MetalDialect(bool singlePrecision = false);
}
