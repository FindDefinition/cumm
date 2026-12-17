# SPDX-License-Identifier: Apache-2.0
"""Runtime-compiled (NVRTC on CUDA, hipRTC on HIP) GEMM kernels, launched
through run_nvrtc_gemm_kernel in each supported parameter mode and compared
with numpy.
"""

import numpy as np
import pytest

from cumm.constants import CUMM_CPU_ONLY_BUILD

pytestmark = pytest.mark.skipif(CUMM_CPU_ONLY_BUILD,
                                reason="needs a GPU build of cumm")

_DTYPES = ["f32,f32,f32,f32,f32", "f16,f16,f16,f32,f32"]


def _modes():
    from cumm.gemm.constants import NVRTCMode
    return [NVRTCMode.ConstantMemory, NVRTCMode.KernelAndCPU, NVRTCMode.Direct]


def _compile(params, nvrtc_mode):
    from cumm.gemm.constants import NVRTCConstants, NVRTCMode
    from cumm.gemm.main import gen_gemm_kernels
    from cumm.nvrtc import CummNVRTCModule
    ker = gen_gemm_kernels(params, nvrtc_mode=nvrtc_mode)
    ker.namespace = "rtc_gemm"
    custom_names = []
    if nvrtc_mode == NVRTCMode.ConstantMemory:
        custom_names = [f"&rtc_gemm::{NVRTCConstants.CONSTANT_PARAM_KEY}"]
    mod = CummNVRTCModule([ker], custom_names=custom_names)
    mod.load()
    return ker, mod


def _nvrtc_params(ker, mod, nvrtc_mode):
    from cumm import tensorview as tv
    from cumm.gemm.constants import NVRTCConstants, NVRTCMode
    p = tv.gemm.NVRTCParams()
    p.cumodule = mod.get_cpp_object()
    p.mode = nvrtc_mode.value
    p.num_threads = ker.num_threads
    p.smem_size = ker.smem_size
    p.kernel_name = mod.get_lowered_name("rtc_gemm::gemm_kernel")
    if nvrtc_mode in (NVRTCMode.KernelAndCPU, NVRTCMode.ConstantMemory):
        p.init_kernel_name = mod.get_lowered_name(
            "rtc_gemm::nvrtc_kernel_cpu_out")
        p.param_size = mod.const_values[
            f"rtc_gemm::{NVRTCConstants.SIZEOF_KEY}"]
        p.param_storage = tv.empty([p.param_size], tv.uint8, 0)
        if nvrtc_mode == NVRTCMode.KernelAndCPU:
            p.param_storage_cpu = tv.empty([p.param_size], tv.uint8, -1,
                                           pinned=True)
        else:
            p.constant_name = mod.get_lowered_name(
                f"&rtc_gemm::{NVRTCConstants.CONSTANT_PARAM_KEY}")
    return p


def _run_rtc_gemm(params, m, n, k):
    """compile one kernel at run time in every mode and compare it with
    numpy."""
    from cumm import dtypes
    from cumm import tensorview as tv
    from gpu_utils import from_tv, gen_data, rounding_atol, to_tv
    ta, tb = params.trans_a, params.trans_b
    rng = np.random.default_rng(0)
    a = gen_data(rng, [k, m] if ta else [m, k], params.dtype_a)
    b = gen_data(rng, [n, k] if tb else [k, n], params.dtype_b)
    ref = (a.T if ta else a).astype(np.float64) @ (b.T if tb else b).astype(
        np.float64)
    for mode in _modes():
        ker, mod = _compile(params, mode)
        assert f"rtc_gemm::{'kSizeOfParams'}" in mod.const_values or \
            mode.value == 1
        algo = tv.gemm.GemmAlgoDesp()
        algo.tile_shape = params.ts
        algo.warp_tile_shape = params.wts
        if params.tensorop is not None:
            algo.tensorop = list(params.tensorop.shape)
        algo.num_stage = params.num_stage
        algo.dacc = params.dtype_acc.tv_dtype
        algo.dcomp = params.dtype_comp.tv_dtype
        algo.algo = params.algo.value
        algo.trans_a = ta
        algo.trans_b = tb
        algo.trans_c = False
        algo.element_per_access_a = ker.input_spec.input_iter_a.element_per_acc
        algo.element_per_access_b = ker.input_spec.input_iter_b.element_per_acc
        algo.element_per_access_c = ker.output_spec.out_iter.element_per_acc
        gp = tv.gemm.GemmParams()
        gp.algo_desp = algo
        gp.split_k_slices = 1
        a_tv = to_tv(a, params.dtype_a)
        b_tv = to_tv(b, params.dtype_b)
        c_tv = tv.zeros([m, n], params.dtype_c.tv_dtype, 0)
        gp.a, gp.b, gp.c = a_tv, b_tv, c_tv
        gp.alpha, gp.beta = 1.0, 0.0
        gp.nvrtc_params = _nvrtc_params(ker, mod, mode)
        tv.gemm.run_nvrtc_gemm_kernel(gp)
        out = from_tv(c_tv, params.dtype_c).astype(np.float64)
        atol = rounding_atol(params.dtype_c, params.dtype_acc, k,
                             np.abs(ref).max())
        np.testing.assert_allclose(out, ref, rtol=0, atol=max(atol, 1e-5),
                                   err_msg=f"{ker.get_algo_name()} {mode}")


@pytest.mark.parametrize("ds", _DTYPES)
@pytest.mark.parametrize("trans", [(False, False), (True, False),
                                   (False, True)])
def test_nvrtc_gemm(ds, trans):
    from cumm.gemm import kernel
    from cumm.gemm.main import GemmAlgoParams
    ta, tb = trans
    params = GemmAlgoParams((64, 64, 16) if ds.startswith("f16") else
                            (64, 64, 8), (32, 32, 8), 2, ds, ta, tb, False,
                            kernel.GemmAlgo.Simt, None)
    _run_rtc_gemm(params, 133, 70, 96)


@pytest.mark.parametrize("tile_k", [32, 64])
@pytest.mark.parametrize("algo_name", ["AmdMfma", "AmdWmma"])
@pytest.mark.parametrize("ds", ["f16,f16,f16,f32,f32",
                                "bf16,bf16,f32,f32,f32"])
def test_nvrtc_matrix_instruction_gemm(algo_name, ds, tile_k):
    """the AMD matrix-instruction family the device supports, compiled at
    run time. Tile K 64 takes 32-K steps on gfx1250."""
    from cumm import tensorview as tv
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.gemm import kernel
    from cumm.gemm.algospec.core import (TensorOp,
                                         get_available_algo_str_from_gfx)
    from cumm.gemm.main import GemmAlgoParams
    if (not CUMM_HIP_BUILD or algo_name not in
            get_available_algo_str_from_gfx(tv.get_device_arch())):
        pytest.skip(f"device has no {algo_name}")
    params = GemmAlgoParams((64, 64, tile_k), (32, 32, tile_k), 2, ds, False,
                            True, False, kernel.GemmAlgo(algo_name),
                            TensorOp((16, 16, 16)))
    _run_rtc_gemm(params, 136, 72, 96)


def test_dynamic_parallelism_refused_on_hip():
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.gemm import kernel
    from cumm.gemm.constants import NVRTCMode
    from cumm.gemm.main import GemmAlgoParams, gen_gemm_kernels
    if not CUMM_HIP_BUILD:
        pytest.skip("HIP only")
    params = GemmAlgoParams((64, 64, 8), (32, 32, 8), 2, _DTYPES[0], False,
                            False, False, kernel.GemmAlgo.Simt, None)
    with pytest.raises(NotImplementedError):
        gen_gemm_kernels(params, nvrtc_mode=NVRTCMode.DynamicParallism)
