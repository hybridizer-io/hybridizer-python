// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

#include "core/TargetDialect.h"

namespace hybpy
{
	// What the transcoder writes for Metal, in either format: binary64 in
	// software (the default) or the GPU's own binary32. Defined on every
	// platform, so that processfunction(f, target="metal") and the golden
	// record of the Metal source work where there is no Metal to run it.
	// Reached from outside backends/metal/ only through Backend::dialect()
	// and Backend::dialectFor().
	const TargetDialect* MetalDialect(RealFormat real = RealFormat::Binary64);
}
