// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The runtime header every generated kernel includes. It picks the target's
// prelude, then the Python semantics shared by all of them. CUDA is the only
// target so far; HIP and Metal come with their own prelude
// (docs/plan-backends.md).
#pragma once

#include "hybpython.cuda.h"
#include "hybpython.core.h"
