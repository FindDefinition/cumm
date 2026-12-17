// SPDX-License-Identifier: Apache-2.0
// Stands in for the CUDA header of the same name on HIP builds.
#pragma once
#include "../compat.h"
#if !defined(__HIPCC_RTC__)
#include <hip/hip_cooperative_groups.h>
#endif
