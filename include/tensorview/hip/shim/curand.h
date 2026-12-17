// SPDX-License-Identifier: Apache-2.0
// Stands in for the CUDA header of the same name on HIP builds.
#pragma once
#include "../compat.h"
#include <hiprand/hiprand.h>

#define curandGenerator_t hiprandGenerator_t
#define curandStatus_t hiprandStatus_t
#define CURAND_STATUS_SUCCESS HIPRAND_STATUS_SUCCESS
#define CURAND_RNG_PSEUDO_DEFAULT HIPRAND_RNG_PSEUDO_DEFAULT
#define curandCreateGenerator hiprandCreateGenerator
#define curandDestroyGenerator hiprandDestroyGenerator
#define curandSetPseudoRandomGeneratorSeed hiprandSetPseudoRandomGeneratorSeed
#define curandGenerateUniform hiprandGenerateUniform
#define curandGenerateUniformDouble hiprandGenerateUniformDouble
