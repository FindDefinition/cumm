// SPDX-License-Identifier: Apache-2.0

// HIP counterpart of tensorview/cuda/driver.h. The HIP module API lives in
// amdhip64, which the HIP build links directly, so nothing is loaded at run
// time. Linking against a device runtime library (the CUDA cuLink* path used
// for dynamic parallelism) has no HIP equivalent and reports
// hipErrorNotSupported.
#pragma once

#include <cuda.h>
#include <hip/hiprtc.h>
#include <tensorview/core/common.h>

namespace tv {

class CUDADriverWrapper {
public:
  CUDADriverWrapper() = default;
  CUDADriverWrapper(const CUDADriverWrapper &) = delete;
  CUDADriverWrapper &operator=(const CUDADriverWrapper &) = delete;

  CUresult cuDrvModuleUnload(CUmodule hmod) const {
    return hipModuleUnload(hmod);
  }
  CUresult cuDrvModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod,
                                const char *name) const {
    return hipModuleGetGlobal(dptr, bytes, hmod, name);
  }
  CUresult cuDrvModuleLoadDataEx(CUmodule *module, const void *image,
                                 unsigned int numOptions, CUjit_option *options,
                                 void **optionValues) const {
    return hipModuleLoadDataEx(module, image, numOptions, options,
                               optionValues);
  }
  CUresult cuDrvModuleGetFunction(CUfunction *hfunc, CUmodule hmod,
                                  const char *name) const {
    return hipModuleGetFunction(hfunc, hmod, name);
  }
  CUresult cuDrvLinkAddFile(CUlinkState, CUjitInputType, const char *,
                            uint32_t, CUjit_option *, void **) const {
    return hipErrorNotSupported;
  }
  CUresult cuDrvLinkAddData(CUlinkState, CUjitInputType, void *, size_t,
                            const char *, uint32_t, CUjit_option *,
                            void **) const {
    return hipErrorNotSupported;
  }
  CUresult cuDrvLinkCreate(uint32_t, CUjit_option *, void **,
                           CUlinkState *) const {
    return hipErrorNotSupported;
  }
  CUresult cuDrvLinkDestroy(CUlinkState) const { return hipErrorNotSupported; }
  CUresult cuDrvLinkComplete(CUlinkState, void **, size_t *) const {
    return hipErrorNotSupported;
  }
  CUresult cuDrvLaunchKernel(CUfunction f, uint32_t gridDimX, uint32_t gridDimY,
                             uint32_t gridDimZ, uint32_t blockDimX,
                             uint32_t blockDimY, uint32_t blockDimZ,
                             uint32_t sharedMemBytes, CUstream hStream,
                             void **kernelParams, void **extra) const {
    return hipModuleLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX,
                                 blockDimY, blockDimZ, sharedMemBytes, hStream,
                                 kernelParams, extra);
  }
  CUresult cuDrvLaunchCooperativeKernel(
      CUfunction f, uint32_t gridDimX, uint32_t gridDimY, uint32_t gridDimZ,
      uint32_t blockDimX, uint32_t blockDimY, uint32_t blockDimZ,
      uint32_t sharedMemBytes, CUstream hStream, void **kernelParams) const {
    return hipModuleLaunchCooperativeKernel(
        f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
        sharedMemBytes, hStream, kernelParams);
  }
  CUresult cuDrvFuncSetAttribute(CUfunction, CUfunction_attribute,
                                 int) const {
    // HIP has no per-function dynamic shared memory opt-in or carveout for
    // module functions; every kernel may use up to the device limit.
    return hipSuccess;
  }
  CUresult cuDrvGetErrorName(CUresult error, const char **pStr) const {
    return hipDrvGetErrorName(error, pStr);
  }
  CUresult cuDrvFuncGetAttribute(int *pi, CUfunction_attribute attrib,
                                 CUfunction hfunc) const {
    return hipFuncGetAttribute(pi, attrib, hfunc);
  }
};

} // namespace tv
