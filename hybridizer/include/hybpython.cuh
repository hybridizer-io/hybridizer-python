// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The runtime header every generated kernel includes. It picks the target's
// prelude -- HIP's under hiprtc or hipcc, CUDA's otherwise -- then the Python
// semantics shared by all of them. Metal will come with its own prelude
// (docs/plan-backends.md).
#pragma once

#if defined(__HIPCC__) || defined(__HIPCC_RTC__)
#include "hybpython.hip.h"
#else
#include "hybpython.cuda.h"
#endif
#include "hybpython.core.h"
