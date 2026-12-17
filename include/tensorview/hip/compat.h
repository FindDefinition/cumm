// SPDX-License-Identifier: Apache-2.0

// Maps the CUDA runtime, driver, fp16/bf16 and RTC spellings used by
// tensorview and the generated kernels to HIP. Included only on HIP builds,
// through the headers in tensorview/hip/shim, which stand in for the CUDA
// headers of the same name. Host compilers (g++, MSVC) include it too, so it
// must stay host-includable.
#pragma once

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#if !defined(__HIPCC_RTC__)
#include <hip/hip_runtime.h>
#endif
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#if !defined(__HIPCC_RTC__)

// types
#define cudaError_t hipError_t
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaFuncAttributes hipFuncAttributes
#define cudaMemcpyKind hipMemcpyKind
#define CUresult hipError_t
#define CUdeviceptr hipDeviceptr_t
#define CUfunction hipFunction_t
#define CUmodule hipModule_t
#define CUstream hipStream_t
#define CUjit_option hipJitOption
#define CUfunction_attribute hipFunction_attribute
#define CUlinkState hiprtcLinkState
#define CUjitInputType hiprtcJITInputType

// enums and constants
#define cudaSuccess hipSuccess
#define CUDA_SUCCESS hipSuccess
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyHostToHost hipMemcpyHostToHost
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaFuncAttributeMaxDynamicSharedMemorySize                            \
  hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout                         \
  hipFuncAttributePreferredSharedMemoryCarveout
#define cudaMemAttachGlobal hipMemAttachGlobal
#define CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK                                \
  HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
#define CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
#define CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES
#define CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
#define CU_FUNC_ATTRIBUTE_NUM_REGS HIP_FUNC_ATTRIBUTE_NUM_REGS
#define CU_FUNC_ATTRIBUTE_PTX_VERSION HIP_FUNC_ATTRIBUTE_PTX_VERSION
#define CU_FUNC_ATTRIBUTE_BINARY_VERSION HIP_FUNC_ATTRIBUTE_BINARY_VERSION
#define CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES                        \
  HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
#define CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT                     \
  HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
#define CU_JIT_INPUT_PTX HIPRTC_JIT_INPUT_LLVM_BITCODE
#define CU_JIT_INPUT_LIBRARY HIPRTC_JIT_INPUT_LLVM_ARCHIVES_OF_BUNDLED_BITCODE

// runtime API
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceReset hipDeviceReset
#define cudaMalloc hipMalloc
#define cudaMallocHost(ptr, size) hipHostMalloc(ptr, size, hipHostMallocDefault)
#define cudaMallocManaged hipMallocManaged
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamCreate hipStreamCreate
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaEventCreate hipEventCreate
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaFuncSetAttribute(func, attr, value)                                \
  hipFuncSetAttribute(reinterpret_cast<const void *>(func), attr, value)
#define cudaFuncGetAttributes(attr, func)                                      \
  hipFuncGetAttributes(attr, reinterpret_cast<const void *>(func))
#define cudaLaunchKernel hipLaunchKernel
#define cudaProfilerStart hipProfilerStart
#define cudaProfilerStop hipProfilerStop

// driver API
#define cuGetErrorString hipDrvGetErrorString
#define cuGetErrorName hipDrvGetErrorName
#define cuMemsetD8 hipMemsetD8
#define cuMemsetD16 hipMemsetD16
#define cuMemsetD32 hipMemsetD32
#define cuMemsetD8Async hipMemsetD8Async
#define cuMemsetD16Async hipMemsetD16Async
#define cuMemsetD32Async hipMemsetD32Async
#define cuModuleLoadDataEx hipModuleLoadDataEx
#define cuModuleUnload hipModuleUnload
#define cuModuleGetFunction hipModuleGetFunction
#define cuModuleGetGlobal hipModuleGetGlobal
#define cuLaunchKernel hipModuleLaunchKernel
#define cuFuncGetAttribute hipFuncGetAttribute

#endif // !defined(__HIPCC_RTC__)

// fp16 / bf16 names
#define __nv_bfloat16 __hip_bfloat16
#define __nv_bfloat162 __hip_bfloat162

#if defined(__HIPCC__)
namespace tv {
// CUDA bf16 functions missing from hip_bf16.h. Declared in tv, where the
// callers live, so a later HIP that adds them causes no conflict.
__host__ __device__ inline __hip_bfloat162 __floats2bfloat162_rn(float a,
                                                                 float b) {
  return __float22bfloat162_rn(make_float2(a, b));
}
} // namespace tv
#endif

#if defined(__HIPCC__) || defined(__HIPCC_RTC__)
// CUDA code passes 32-bit lane masks (0xffffffff) to the *_sync warp
// functions, which HIP declares for 64-bit masks only. Here a 32-bit mask
// names a 32-lane logical warp: lanes 0-31 of a wave32 wavefront, or either
// half of a wave64 one. Shuffles default to width 32 and votes cover the
// caller's half, so code written for 32-lane warps behaves the same on both
// wavefront sizes.
__device__ inline unsigned __hip_lane_half_ballot(int predicate) {
  return static_cast<unsigned>(__ballot(predicate) >> (__lane_id() & 32));
}
template <typename T>
__device__ inline T __shfl_sync(unsigned mask, T var, int src_lane,
                                int width = 32) {
  return __shfl(var, src_lane, width);
}
template <typename T>
__device__ inline T __shfl_up_sync(unsigned mask, T var, unsigned int delta,
                                   int width = 32) {
  return __shfl_up(var, delta, width);
}
template <typename T>
__device__ inline T __shfl_down_sync(unsigned mask, T var, unsigned int delta,
                                     int width = 32) {
  return __shfl_down(var, delta, width);
}
template <typename T>
__device__ inline T __shfl_xor_sync(unsigned mask, T var, int lane_mask,
                                    int width = 32) {
  return __shfl_xor(var, lane_mask, width);
}
__device__ inline unsigned __ballot_sync(unsigned mask, int predicate) {
  return __hip_lane_half_ballot(predicate) & mask;
}
__device__ inline int __all_sync(unsigned mask, int predicate) {
  return __ballot_sync(mask, predicate) == (__hip_lane_half_ballot(1) & mask);
}
__device__ inline int __any_sync(unsigned mask, int predicate) {
  return __ballot_sync(mask, predicate) != 0;
}
#endif
