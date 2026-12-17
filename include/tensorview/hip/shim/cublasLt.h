// SPDX-License-Identifier: Apache-2.0
// Stands in for the CUDA header of the same name on HIP builds.
#pragma once
#include "../compat.h"
#include <hipblaslt/hipblaslt.h>

#define cublasStatus_t hipblasStatus_t
#define cublasLtHandle_t hipblasLtHandle_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define cublasLtCreate hipblasLtCreate
#define cublasLtDestroy hipblasLtDestroy
