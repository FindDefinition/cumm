// SPDX-License-Identifier: Apache-2.0
// Stands in for the CUDA header of the same name on HIP builds.
#pragma once
#include "../compat.h"
#include <hip/hip_complex.h>

#define cuFloatComplex hipFloatComplex
#define cuDoubleComplex hipDoubleComplex
#define cuComplex hipComplex
#define cuCrealf hipCrealf
#define cuCimagf hipCimagf
#define cuCreal hipCreal
#define cuCimag hipCimag
#define make_cuFloatComplex make_hipFloatComplex
#define make_cuDoubleComplex make_hipDoubleComplex
