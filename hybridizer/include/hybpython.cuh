// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The runtime header every generated kernel includes. It picks the target's
// prelude -- Metal's under the Metal compiler, HIP's under hiprtc or hipcc,
// CUDA's otherwise -- then the Python semantics shared by all of them.
#pragma once

#if defined(__METAL_VERSION__)
#include "hybpython.metal.h"
#elif defined(__HIPCC__) || defined(__HIPCC_RTC__)
#include "hybpython.hip.h"
#else
#include "hybpython.cuda.h"
#endif
#include "hybpython.core.h"
