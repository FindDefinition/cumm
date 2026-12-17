// SPDX-License-Identifier: Apache-2.0
// Stands in for the CUDA header of the same name on HIP builds.
#pragma once
#include "../compat.h"
#include <hipblaslt/hipblaslt.h>

#define cublasStatus_t hipblasStatus_t
#define cublasLtHandle_t hipblasLtHandle_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_NOT_INITIALIZED HIPBLAS_STATUS_NOT_INITIALIZED
#define CUBLAS_STATUS_ALLOC_FAILED HIPBLAS_STATUS_ALLOC_FAILED
#define CUBLAS_STATUS_INVALID_VALUE HIPBLAS_STATUS_INVALID_VALUE
#define CUBLAS_STATUS_ARCH_MISMATCH HIPBLAS_STATUS_ARCH_MISMATCH
#define CUBLAS_STATUS_MAPPING_ERROR HIPBLAS_STATUS_MAPPING_ERROR
#define CUBLAS_STATUS_EXECUTION_FAILED HIPBLAS_STATUS_EXECUTION_FAILED
#define CUBLAS_STATUS_INTERNAL_ERROR HIPBLAS_STATUS_INTERNAL_ERROR
#define CUBLAS_STATUS_NOT_SUPPORTED HIPBLAS_STATUS_NOT_SUPPORTED
#define cublasLtCreate hipblasLtCreate
#define cublasLtDestroy hipblasLtDestroy

#define cudaDataType_t hipDataType
#define cudaDataType hipDataType
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_64F HIP_R_64F
#define CUDA_R_8I HIP_R_8I
#define CUDA_R_8U HIP_R_8U
#define CUDA_R_32I HIP_R_32I
#define CUDA_R_32U HIP_R_32U

#define cublasComputeType_t hipblasComputeType_t
#define CUBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F_FAST_TF32
#define CUBLAS_COMPUTE_64F HIPBLAS_COMPUTE_64F
#define CUBLAS_COMPUTE_32I HIPBLAS_COMPUTE_32I

#define cublasOperation_t hipblasOperation_t
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_C HIPBLAS_OP_C

#define cublasLtMatmulDesc_t hipblasLtMatmulDesc_t
#define cublasLtMatrixLayout_t hipblasLtMatrixLayout_t
#define cublasLtMatmulPreference_t hipblasLtMatmulPreference_t
#define cublasLtMatmulAlgo_t hipblasLtMatmulAlgo_t
#define cublasLtMatmulHeuristicResult_t hipblasLtMatmulHeuristicResult_t
#define cublasLtMatmulDescAttributes_t hipblasLtMatmulDescAttributes_t
#define cublasLtMatmulPreferenceAttributes_t hipblasLtMatmulPreferenceAttributes_t
#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES \
  HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES

#define cublasLtMatmulDescDestroy hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayoutCreate hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatmulPreferenceCreate hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute \
  hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul hipblasLtMatmul

inline hipblasStatus_t cublasLtMatmulDescCreate(hipblasLtMatmulDesc_t *desc,
                                                hipblasComputeType_t compute,
                                                hipDataType scale) {
  return hipblasLtMatmulDescCreate(desc, compute, scale);
}

// the CUDA 10 form: one type for computing and scaling. HIP defines no
// CUDART_VERSION, so code that checks it for the form above calls this one.
inline hipblasStatus_t cublasLtMatmulDescCreate(hipblasLtMatmulDesc_t *desc,
                                                hipDataType type) {
  hipblasComputeType_t compute;
  switch (type) {
  case HIP_R_16F:
    compute = HIPBLAS_COMPUTE_16F;
    break;
  case HIP_R_32F:
    compute = HIPBLAS_COMPUTE_32F;
    break;
  case HIP_R_64F:
    compute = HIPBLAS_COMPUTE_64F;
    break;
  case HIP_R_32I:
    compute = HIPBLAS_COMPUTE_32I;
    break;
  default:
    return HIPBLAS_STATUS_NOT_SUPPORTED;
  }
  return hipblasLtMatmulDescCreate(desc, compute, type);
}
