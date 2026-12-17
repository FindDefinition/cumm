# SPDX-License-Identifier: Apache-2.0
"""GPU implicit-GEMM convolution tests: dense NHWC convolution (2D and 3D,
forward and backward input) and the sparse mask iterators used for sparse
convolution (forward, backward input, backward weight), each compared with
a numpy reference. The SIMT kernels run everywhere; the AMD
matrix-instruction kernels where the device has them.

Set CUMM_TEST_BUILD_DIR to keep the built modules between runs.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from cumm.constants import CUMM_CPU_ONLY_BUILD
from gpu_utils import (assert_rounded_output, from_tv, gen_data,
                       rounding_atol, to_tv, zeros_tv)

pytestmark = pytest.mark.skipif(CUMM_CPU_ONLY_BUILD,
                                reason="needs a GPU build of cumm")

_BUILD_ROOT = Path(
    os.getenv("CUMM_TEST_BUILD_DIR",
              str(Path(__file__).parent / "build" / "test_conv")))

SPARSE_NDIM = 3


def simt_conv_params():
    from cumm.conv.bases import NHWC, ConvIterAlgo
    from cumm.conv.main import (ConvFwdAndBwdInput, gen_gemm_params,
                                gen_spwgrad_params)
    from cumm.gemm.algospec.core import GemmAlgo
    res = []
    for ndim in [2, 3]:
        res += gen_gemm_params(ConvFwdAndBwdInput, (64, 64, 8), (32, 32, 8),
                               ndim, ConvIterAlgo.Optimized, 2,
                               ["f32,f32,f32,f32,f32"], NHWC, NHWC, NHWC,
                               GemmAlgo.Simt, None)
    res += gen_gemm_params(ConvFwdAndBwdInput, (64, 64, 16), (32, 32, 8), 2,
                           ConvIterAlgo.Optimized, 2, ["f16,f16,f16,f32,f32"],
                           NHWC, NHWC, NHWC, GemmAlgo.Simt, None)
    for ds in ["f32,f32,f32,f32,f32", "f16,f16,f16,f32,f32"]:
        res += gen_gemm_params(ConvFwdAndBwdInput, (64, 32, 32), (32, 32, 8),
                               SPARSE_NDIM, ConvIterAlgo.Optimized, 2, ds,
                               NHWC, NHWC, NHWC, GemmAlgo.Simt, None,
                               mask_sparse=True, increment_k_first=True,
                               dynamic_mask=False)
        res += gen_spwgrad_params((64, 32, 32), (32, 32, 8), SPARSE_NDIM,
                                  ConvIterAlgo.Optimized, 2, ds, NHWC, NHWC,
                                  NHWC, GemmAlgo.Simt, None,
                                  mask_sparse=True, increment_k_first=True)
    return res


def matrix_conv_params(algo):
    from cumm.conv.bases import NHWC, ConvIterAlgo
    from cumm.conv.main import (ConvFwd, ConvFwdAndBwdInput, gen_gemm_params,
                                gen_spwgrad_params)
    from cumm.gemm.algospec.core import GemmAlgo, TensorOp
    top = TensorOp((16, 16, 16))
    res = []
    res += gen_gemm_params(ConvFwdAndBwdInput, (64, 64, 32), (32, 32, 32), 2,
                           ConvIterAlgo.Optimized, 2,
                           ["f16,f16,f16,f32,f32", "bf16,bf16,bf16,f32,f32"],
                           NHWC, NHWC, NHWC, algo, top)
    res += gen_gemm_params(ConvFwd, (64, 64, 32), (32, 32, 32), 2,
                           ConvIterAlgo.Optimized, 2, ["f16,f16,f32,f32,f32"],
                           NHWC, NHWC, NHWC, algo, top)
    if algo == GemmAlgo.AmdWmma:
        # two 32-K steps per tile on gfx1250
        res += gen_gemm_params(ConvFwdAndBwdInput, (64, 64, 64), (32, 32, 64),
                               2, ConvIterAlgo.Optimized, 2,
                               ["f16,f16,f16,f32,f32"], NHWC, NHWC, NHWC, algo,
                               top)
    for ds in ["f16,f16,f16,f32,f32", "bf16,bf16,bf16,f32,f32"]:
        res += gen_gemm_params(ConvFwdAndBwdInput, (64, 64, 32), (32, 32, 32),
                               SPARSE_NDIM, ConvIterAlgo.Optimized, 2, ds,
                               NHWC, NHWC, NHWC, algo, top, mask_sparse=True,
                               increment_k_first=True, dynamic_mask=False)
        res += gen_spwgrad_params((64, 64, 32), (32, 32, 32), SPARSE_NDIM,
                                  ConvIterAlgo.Optimized, 2, ds, NHWC, NHWC,
                                  NHWC, algo, top, mask_sparse=True,
                                  increment_k_first=True)
    return res


def build_conv_module(params, name: str):
    import pccm
    from cumm.common import get_hip_build_kwargs
    from cumm.conv.main import ConvMainUnitTest
    cu = ConvMainUnitTest(params)
    # a namespace per module: pybind11 refuses two modules binding the same
    # C++ type in one process.
    cu.namespace = f"conv_test.{name}"
    build_dir = _BUILD_ROOT / name
    lib = pccm.builder.build_pybind([cu],
                                    build_dir / name,
                                    build_dir=build_dir / "build",
                                    pybind_file_suffix=".cc",
                                    verbose=False,
                                    disable_anno=True,
                                    std="c++17",
                                    **get_hip_build_kwargs())
    return getattr(lib.conv_test, name).ConvMainUnitTest


@pytest.fixture(scope="module")
def simt_lib():
    return build_conv_module(simt_conv_params(), "conv_simt")


def _device_algos():
    from cumm import tensorview as tv
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.gemm.algospec.core import get_available_algo_str_from_gfx
    if not CUMM_HIP_BUILD:
        return []
    return get_available_algo_str_from_gfx(tv.get_device_arch())


def _op(desp):
    from cumm.conv.bases import ConvOpType
    return ConvOpType(int(desp.op_type.value))


def _dtypes(desp):
    """dtypes of (input, weight, output, accumulator) of a conv desp."""
    from cumm import dtypes
    from cumm.conv.bases import ConvOpType
    abc = [dtypes.get_dtype_from_tvdtype(d)
           for d in (desp.dtype_a, desp.dtype_b, desp.dtype_c)]
    acc = dtypes.get_dtype_from_tvdtype(desp.dacc)
    op = _op(desp)
    if op == ConvOpType.kForward:
        return abc[0], abc[1], abc[2], acc
    elif op == ConvOpType.kBackwardInput:
        return abc[2], abc[1], abc[0], acc
    return abc[1], abc[2], abc[0], acc


def _written(desp):
    """dtypes of the tensor a conv desp writes and of its accumulator."""
    from cumm.conv.bases import ConvOpType
    di, dw, do, acc = _dtypes(desp)
    written = {
        ConvOpType.kForward: do,
        ConvOpType.kBackwardInput: di,
        ConvOpType.kBackwardWeight: dw
    }[_op(desp)]
    return written, acc


def _check(desp, out, red, ref):
    """compare the tensor a conv desp wrote with the fp64 reference."""
    from cumm import dtypes
    written, acc = _written(desp)
    atol = rounding_atol(written, acc, red, np.abs(ref).max())
    np.testing.assert_allclose(out, ref, rtol=0, atol=atol,
                               err_msg=str(desp))
    if (written in (dtypes.float16, dtypes.bfloat16)
            and acc == dtypes.float32):
        assert_rounded_output(out, ref, written, acc, red, str(desp))


def _window_slices(kidx, dil, stride, out_dims):
    sl = [slice(None)]
    for i in range(len(kidx)):
        start = kidx[i] * dil[i]
        sl.append(slice(start, start + stride[i] * out_dims[i], stride[i]))
    sl.append(slice(None))
    return tuple(sl)


def run_dense_case(lib, desp, n, spatial, c, k, ksize, pad, stride, dil, seed):
    """size-preserving dense convolution: the dense iterators decompose the
    GEMM row index with the input (forward) or output (backward input)
    dimensions, so only convolutions whose output size equals the input
    size are supported."""
    from cumm import tensorview as tv
    from cumm.conv.bases import ConvOpType
    rng = np.random.default_rng(seed)
    ndim = len(spatial)
    op = _op(desp)
    di, dw, do, _ = _dtypes(desp)
    x = gen_data(rng, [n, *spatial, c], di)
    w = gen_data(rng, [k, *ksize, c], dw)
    out_dims = [(spatial[i] + 2 * pad[i] - dil[i] * (ksize[i] - 1) - 1) //
                stride[i] + 1 for i in range(ndim)]
    dout = gen_data(rng, [n, *out_dims, k], do)
    xf, wf, df = (a.astype(np.float64) for a in (x, w, dout))
    params = tv.gemm.ConvParams(ndim, desp.op_type)
    params.conv_algo_desp = desp
    params.padding = list(pad)
    params.stride = list(stride)
    params.dilation = list(dil)
    params.beta = 0.0
    params.split_k_slices = 1
    if op == ConvOpType.kForward:
        xp = np.pad(xf, [(0, 0)] + [(p, p) for p in pad] + [(0, 0)])
        ref = np.zeros([n, *out_dims, k])
        for kidx in np.ndindex(*ksize):
            ref += xp[_window_slices(kidx, dil, stride, out_dims)] @ wf[
                (slice(None), *kidx, slice(None))].T
        res_tv, res_dtype = zeros_tv(ref.shape, do), do
        params.input, params.weight, params.output = to_tv(x, di), to_tv(
            w, dw), res_tv
        red = c * int(np.prod(ksize))
    else:
        assert op == ConvOpType.kBackwardInput
        refp = np.zeros([n] + [spatial[i] + 2 * pad[i]
                               for i in range(ndim)] + [c])
        for kidx in np.ndindex(*ksize):
            refp[_window_slices(kidx, dil, stride, out_dims)] += df @ wf[
                (slice(None), *kidx, slice(None))]
        ref = refp[tuple([slice(None)] +
                         [slice(pad[i], pad[i] + spatial[i])
                          for i in range(ndim)] + [slice(None)])]
        res_tv, res_dtype = zeros_tv(x.shape, di), di
        params.input, params.weight, params.output = res_tv, to_tv(
            w, dw), to_tv(dout, do)
        red = k * int(np.prod(ksize))
    lib.implicit_gemm2(params)
    out = from_tv(res_tv, res_dtype).astype(np.float64)
    _check(desp, out, red, ref)


def run_dense_all(lib):
    count = 0
    for desp in lib.get_all_conv_algo_desp():
        if desp.mask_sparse:
            continue
        if desp.ndim == 2:
            cases = [(2, [13, 17], 16, 24, [3, 3], [1, 1], [1, 1], [1, 1]),
                     (1, [20, 9], 32, 40, [3, 5], [1, 2], [1, 1], [1, 1])]
        else:
            cases = [(1, [7, 9, 6], 16, 24, [3, 3, 3], [1, 1, 1], [1, 1, 1],
                      [1, 1, 1])]
        for i, case in enumerate(cases):
            n, spatial, c, k = case[:4]
            if not desp.supported(n * int(np.prod(spatial)), k, c, c, k, -1):
                continue
            run_dense_case(lib, desp, *case, seed=i)
            count += 1
    assert count > 0


def _subm_pairs(rng, num_points, grid, ndim):
    """submanifold pairs for a 3^ndim kernel over random voxels.
    pair[k, o] is the input index read by output o at kernel offset k, -1 if
    none. Input and output points are the same set.
    """
    coords = set()
    while len(coords) < num_points:
        coords.add(tuple(rng.integers(0, grid, size=ndim)))
    coords = sorted(coords)
    index = {c: i for i, c in enumerate(coords)}
    offsets = list(np.ndindex(*([3] * ndim)))
    pair = np.full([len(offsets), num_points], -1, np.int32)
    for o, c in enumerate(coords):
        for kk, off in enumerate(offsets):
            nb = tuple(c[i] + off[i] - 1 for i in range(ndim))
            if nb in index:
                pair[kk, o] = index[nb]
    return pair


def _masks(pair):
    mask = np.zeros([pair.shape[1]], np.uint32)
    for kk in range(pair.shape[0]):
        mask |= (pair[kk] >= 0).astype(np.uint32) << np.uint32(kk)
    return mask


def _sorted_masks(pair):
    """the kernels read the row masks in sorted order: mask_argsort gives
    the row order and mask holds the row masks permuted by it."""
    mask = _masks(pair)
    argsort = np.argsort(mask, kind="stable")[::-1].astype(np.int32).copy()
    return mask[argsort], argsort


def run_sparse_case(lib, fwd, bwd, wgrad, pair, c, k, seed):
    """forward (which also writes the per-tile masks backward weight uses),
    backward weight and backward input on one pair table."""
    from cumm import tensorview as tv
    rng = np.random.default_rng(seed)
    kv, num_points = pair.shape
    di, dw, do, _ = _dtypes(fwd)
    x = gen_data(rng, [num_points, c], di)
    w = gen_data(rng, [k, kv, c], dw)
    dout = gen_data(rng, [num_points, k], do)
    xf, wf, df = (a.astype(np.float64) for a in (x, w, dout))
    # backward input gathers from the outputs that read each input, which
    # for submanifold pairs is the mirrored kernel offset.
    pair_bwd = pair[::-1].copy()
    ref_fwd = np.zeros([num_points, k])
    ref_dx = np.zeros([num_points, c])
    ref_dw = np.zeros([k, kv, c])
    for kk in range(kv):
        valid = pair[kk] >= 0
        ref_fwd[valid] += xf[pair[kk][valid]] @ wf[:, kk].T
        ref_dw[:, kk] = df[valid].T @ xf[pair[kk][valid]]
        vb = pair_bwd[kk] >= 0
        ref_dx[vb] += df[pair_bwd[kk][vb]] @ wf[:, kk]
    mask, argsort = _sorted_masks(pair)
    pair_tv = tv.from_numpy(pair).cuda()
    argsort_tv = tv.from_numpy(argsort).cuda()
    mask_width = fwd.tile_shape[0]
    mask_out = tv.zeros([(num_points + mask_width - 1) // mask_width],
                        tv.uint32, 0)
    x_tv, w_tv, do_tv = to_tv(x, di), to_tv(w, dw), to_tv(dout, do)

    o_tv = zeros_tv([num_points, k], do)
    p = tv.gemm.ConvParams(SPARSE_NDIM, fwd.op_type)
    p.conv_algo_desp = fwd
    p.input, p.weight, p.output = x_tv, w_tv, o_tv
    p.mask = tv.from_numpy(mask).cuda()
    p.mask_argsort, p.indices = argsort_tv, pair_tv
    p.mask_output = mask_out
    p.mask_filter = 0xffffffff
    p.mask_width = mask_width
    p.beta = 0.0
    lib.implicit_gemm2(p)
    _check(fwd, from_tv(o_tv, do).astype(np.float64), c * kv, ref_fwd)

    dw_tv = zeros_tv([k, kv, c], dw)
    p = tv.gemm.ConvParams(SPARSE_NDIM, wgrad.op_type)
    p.conv_algo_desp = wgrad
    p.input, p.weight, p.output = x_tv, dw_tv, do_tv
    p.mask, p.mask_argsort, p.indices = mask_out, argsort_tv, pair_tv
    p.mask_filter = 0xffffffff
    p.mask_width = mask_width
    p.split_k_slices = 1
    p.beta = 0.0
    lib.implicit_gemm2(p)
    _check(wgrad, from_tv(dw_tv, dw).astype(np.float64), num_points, ref_dw)

    mask_bwd, argsort_bwd = _sorted_masks(pair_bwd)
    dx_tv = zeros_tv([num_points, c], di)
    p = tv.gemm.ConvParams(SPARSE_NDIM, bwd.op_type)
    p.conv_algo_desp = bwd
    p.input, p.weight, p.output = dx_tv, w_tv, do_tv
    p.mask = tv.from_numpy(mask_bwd).cuda()
    p.mask_argsort = tv.from_numpy(argsort_bwd).cuda()
    p.indices = tv.from_numpy(pair_bwd).cuda()
    p.mask_filter = 0xffffffff
    p.reverse_mask = False
    p.beta = 0.0
    lib.implicit_gemm2(p)
    _check(bwd, from_tv(dx_tv, di).astype(np.float64), k * kv, ref_dx)


def run_sparse_all(lib, channels):
    from cumm.conv.bases import ConvOpType
    pair = _subm_pairs(np.random.default_rng(3), 3000, 24, SPARSE_NDIM)
    groups = {}
    for d in lib.get_all_conv_algo_desp():
        if d.mask_sparse:
            groups.setdefault(_dtypes(d)[0], {})[_op(d)] = d
    assert groups
    for group in groups.values():
        for i, (c, k) in enumerate(channels):
            run_sparse_case(lib, group[ConvOpType.kForward],
                            group[ConvOpType.kBackwardInput],
                            group[ConvOpType.kBackwardWeight], pair, c, k, i)


def test_dense_conv(simt_lib):
    run_dense_all(simt_lib)


def test_sparse_conv(simt_lib):
    run_sparse_all(simt_lib, [(32, 64), (48, 40)])


@pytest.mark.parametrize("algo_name", ["AmdMfma", "AmdWmma"])
def test_matrix_instruction_conv(algo_name):
    from cumm.gemm.algospec.core import GemmAlgo
    if algo_name not in _device_algos():
        pytest.skip(f"device has no {algo_name}")
    lib = build_conv_module(matrix_conv_params(GemmAlgo(algo_name)),
                            f"conv_{algo_name.lower()}")
    run_dense_all(lib)
    # channel counts are multiples of the 128-bit access width
    run_sparse_all(lib, [(32, 64), (64, 48)])


def _rtc_conv_desp(ker):
    """the descriptor a prebuilt module's get_all_conv_algo_desp gives a
    kernel, for launching it runtime-compiled without a prebuilt module."""
    from cumm import tensorview as tv
    p = ker.problem
    d = tv.gemm.ConvAlgoDesp(p.ndim, tv.gemm.ConvOpType(p.op_type.value))
    d.dtype_a, d.dtype_b, d.dtype_c = (ker.dtype_a.tv_dtype,
                                       ker.dtype_b.tv_dtype,
                                       ker.dtype_c.tv_dtype)
    d.dacc, d.dcomp = ker.dtype_acc.tv_dtype, ker.dtype_comp.tv_dtype
    d.trans_a, d.trans_b, d.trans_c = ker.trans_a, ker.trans_b, ker.trans_c
    d.tile_shape = list(ker.tile_shape)
    d.warp_tile_shape = list(ker.warp_tile_shape)
    d.tensorop = list(ker.tensorop) if ker.tensorop is not None else [-1] * 3
    d.num_stage = ker.num_stage
    d.algo = ker.algo.value
    d.split_k_serial_ = ker.splitk_serial
    d.split_k_parallel_ = ker.splitk_parallel
    d.shuffle_type = tv.gemm.ShuffleStrideType(ker.shuffle_stride.value)
    d.element_per_access_a = ker.input_spec.input_iter_a.element_per_acc
    d.element_per_access_b = ker.input_spec.input_iter_b.element_per_acc
    d.element_per_access_c = ker.output_spec.out_iter.element_per_acc
    d.access_per_vector = ker.access_per_vector
    d.min_arch = ker.min_arch() or (0, 0)
    d.iter_algo = tv.gemm.ConvIterAlgo(ker.iter_algo.value)
    d.layout_i = tv.gemm.ConvLayoutType(p.layout_desp_input.layout_type.value)
    d.layout_w = tv.gemm.ConvLayoutType(p.layout_desp_weight.layout_type.value)
    d.layout_o = tv.gemm.ConvLayoutType(p.layout_desp_output.layout_type.value)
    d.interleave_i = p.layout_desp_input.interleave
    d.interleave_w = p.layout_desp_weight.interleave
    d.interleave_o = p.layout_desp_output.interleave
    d.mask_sparse = ker.mask_sparse
    d.increment_k_first = ker.increment_k_first
    d.is_int8_inference = ker.int8_inference
    d.dynamic_mask = ker.dynamic_mask
    assert str(d) == ker.get_algo_name(), (str(d), ker.get_algo_name())
    return d


def _rtc_sparse_fwd_params():
    """the sparse forward kernels compiled at run time: SIMT f32 and the
    device's matrix-instruction family f16."""
    from cumm.conv.bases import ConvOpType
    from cumm.gemm.algospec.core import GemmAlgo
    res = [p for p in simt_conv_params()
           if p.mask_sparse and p.op_type == ConvOpType.kForward and
           p.dtype_a.shortcut() == "f32"][:1]
    for algo in ("AmdMfma", "AmdWmma"):
        if algo in _device_algos():
            res += [p for p in matrix_conv_params(GemmAlgo(algo))
                    if p.mask_sparse and p.op_type == ConvOpType.kForward and
                    p.dtype_a.shortcut() == "f16"][:1]
    return res


@pytest.mark.parametrize("mode_name", ["ConstantMemory", "KernelAndCPU"])
def test_sparse_conv_nvrtc(mode_name):
    """the sparse forward kernel compiled at run time (NVRTC or hipRTC)."""
    from cumm import dtypes
    from cumm import tensorview as tv
    from cumm.conv.main import gen_gemm_kernels
    from cumm.gemm.constants import NVRTCConstants, NVRTCMode
    from cumm.nvrtc import CummNVRTCModule
    mode = NVRTCMode[mode_name]
    for params in _rtc_sparse_fwd_params():
        ker = gen_gemm_kernels(params, nvrtc_mode=mode)
        ker.namespace = "rtc_conv"
        custom_names = []
        if mode == NVRTCMode.ConstantMemory:
            custom_names = [f"&rtc_conv::{NVRTCConstants.CONSTANT_PARAM_KEY}"]
        mod = CummNVRTCModule([ker], custom_names=custom_names)
        mod.load()
        desp = _rtc_conv_desp(ker)
        di, dw, do, _ = _dtypes(desp)
        rng = np.random.default_rng(5)
        num_points = 2000
        pair = _subm_pairs(rng, num_points, 20, SPARSE_NDIM)
        kv = pair.shape[0]
        mask, argsort = _sorted_masks(pair)
        c, k = 32, 64
        x = gen_data(rng, [num_points, c], di)
        w = gen_data(rng, [k, kv, c], dw)
        ref = np.zeros([num_points, k])
        for kk in range(kv):
            valid = pair[kk] >= 0
            ref[valid] += x[pair[kk][valid]].astype(np.float64) @ w[:, kk].T.astype(np.float64)
        o_tv = zeros_tv([num_points, k], do)
        mask_out = tv.zeros([(num_points + desp.tile_shape[0] - 1) // desp.tile_shape[0]],
                            tv.uint32, 0)
        p = tv.gemm.ConvParams(SPARSE_NDIM, desp.op_type)
        p.conv_algo_desp = desp
        p.input, p.weight, p.output = to_tv(x, di), to_tv(w, dw), o_tv
        p.mask = tv.from_numpy(mask).cuda()
        p.mask_argsort = tv.from_numpy(argsort).cuda()
        p.indices = tv.from_numpy(pair).cuda()
        p.mask_output = mask_out
        p.mask_filter = 0xffffffff
        p.mask_width = desp.tile_shape[0]
        p.beta = 0.0
        nv = tv.gemm.NVRTCParams()
        nv.cumodule = mod.get_cpp_object()
        nv.mode = mode.value
        nv.num_threads = ker.num_threads
        nv.smem_size = ker.smem_size
        nv.kernel_name = mod.get_lowered_name("rtc_conv::conv_kernel")
        nv.init_kernel_name = mod.get_lowered_name("rtc_conv::nvrtc_kernel_cpu_out")
        nv.param_size = mod.const_values[f"rtc_conv::{NVRTCConstants.SIZEOF_KEY}"]
        nv.param_storage = tv.empty([nv.param_size], tv.uint8, 0)
        if mode == NVRTCMode.KernelAndCPU:
            nv.param_storage_cpu = tv.empty([nv.param_size], tv.uint8, -1,
                                            pinned=True)
        else:
            nv.constant_name = mod.get_lowered_name(
                f"&rtc_conv::{NVRTCConstants.CONSTANT_PARAM_KEY}")
        p.nvrtc_params = nv
        tv.gemm.run_nvrtc_conv_kernel(p)
        _check(desp, from_tv(o_tv, do).astype(np.float64), c * kv, ref)


@pytest.mark.parametrize("comp", ["f32", "f16"])
def test_int8_inference_conv(comp):
    """int8 forward conv with the per-channel scale and bias epilogue: the
    results round to nearest even and saturate. The scalar epilogue clamps
    with fmaxf/fminf before converting, so a NaN scale gives -128, as on
    CUDA. With the f16 epilogue the inputs keep every product, and every
    sum that doesn't saturate, exact in f16."""
    from cumm import tensorview as tv
    from cumm.conv.bases import NHWC, ConvIterAlgo
    from cumm.conv.main import ConvFwd, gen_gemm_params
    from cumm.gemm.algospec.core import GemmAlgo
    params = gen_gemm_params(ConvFwd, (64, 64, 32), (32, 32, 32), 2,
                             ConvIterAlgo.Optimized, 2, f"s8,s8,s8,s32,{comp}",
                             NHWC, NHWC, NHWC, GemmAlgo.SimtDP4A, None,
                             int8_inference=True)
    lib = build_conv_module(params, f"conv_int8_{comp}")
    rng = np.random.default_rng(0)
    n, spatial, c, k, ksize = 1, [9, 11], 32, 64, [3, 3]
    high = 9 if comp == "f32" else 3
    x = rng.integers(-high + 1, high, size=[n, *spatial, c]).astype(np.int8)
    w = rng.integers(-high + 1, high, size=[k, *ksize, c]).astype(np.int8)
    # exact in fp32, so the rounding of the reference is the kernel's
    scale = rng.choice([0.0625, 0.125, 0.25, 0.5], size=[k]).astype(np.float32)
    if comp == "f32":
        scale[5] = np.nan
    # wider for f16 so that some outputs saturate; above 128 the f16 sum
    # rounds, but those outputs saturate either way
    bias_high = 81 if comp == "f32" else 601
    bias = (rng.integers(-bias_high + 1, bias_high, size=[k]) *
            0.25).astype(np.float32)
    npcomp = np.float32 if comp == "f32" else np.float16
    xp = np.pad(x.astype(np.int64), [(0, 0), (1, 1), (1, 1), (0, 0)])
    acc = np.zeros([n, *spatial, k], np.int64)
    for kidx in np.ndindex(*ksize):
        acc += xp[_window_slices(kidx, [1, 1], [1, 1], spatial)] @ w[
            (slice(None), *kidx, slice(None))].astype(np.int64).T
    val = acc.astype(np.float32) * scale + bias
    ref = np.rint(np.fmin(np.fmax(val, -128), 127))
    count = 0
    for desp in lib.get_all_conv_algo_desp():
        if not desp.supported(n * int(np.prod(spatial)), k, c, c, k, -1):
            continue
        out = tv.zeros([n, *spatial, k], tv.int8, 0)
        p = tv.gemm.ConvParams(2, desp.op_type)
        p.conv_algo_desp = desp
        p.padding, p.stride, p.dilation = [1, 1], [1, 1], [1, 1]
        p.input, p.weight, p.output = tv.from_numpy(x).cuda(), tv.from_numpy(
            w).cuda(), out
        p.bias = tv.from_numpy(bias.astype(npcomp)).cuda()
        p.scale = tv.from_numpy(scale.astype(npcomp)).cuda()
        p.alpha = 1.0
        p.beta = 0.0
        p.split_k_slices = 1
        lib.implicit_gemm2(p)
        np.testing.assert_array_equal(out.cpu().numpy(), ref, err_msg=str(desp))
        count += 1
    assert count > 0


def test_hip_smem_limit():
    """conv kernels that need more shared memory than a HIP block can use
    (64 KiB) are left out by the generators and the kernel module."""
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.conv.bases import NHWC, ConvIterAlgo
    from cumm.conv.main import (ConvFwdAndBwdInput, ConvMainUnitTest,
                                gen_gemm_kernels, gen_gemm_params)
    from cumm.gemm.algospec.core import GemmAlgo
    if not CUMM_HIP_BUILD:
        pytest.skip("HIP build only")
    limit = 64 << 10

    def gen(ts, wts):
        return gen_gemm_params(ConvFwdAndBwdInput, ts, wts, 2,
                               ConvIterAlgo.Optimized, 2,
                               ["f32,f32,f32,f32,f32"], NHWC, NHWC, NHWC,
                               GemmAlgo.Simt, None)

    assert gen((128, 128, 32), (32, 64, 32)) == []
    small = gen((128, 128, 16), (32, 64, 16))
    assert len(small) == 2
    big = small[0].__class__(2, small[0].op_type, ConvIterAlgo.Optimized,
                             (128, 128, 32), (32, 64, 32), 2,
                             "f32,f32,f32,f32,f32", NHWC, NHWC, NHWC,
                             GemmAlgo.Simt)
    assert gen_gemm_kernels(big).smem_size > limit
    assert big.skipped()
    names = ConvMainUnitTest(small + [big]).ker_names
    assert names == [gen_gemm_kernels(p).get_algo_name() for p in small]
    with pytest.raises(ValueError, match="shared memory"):
        ConvMainUnitTest([big])


def test_hip_skips_nvidia_tensor_op():
    """NVIDIA tensor-op descriptors are skipped on HIP without building the
    kernel; the Turing int8 one with access_per_vector=0 cannot be built."""
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.conv.bases import NHWC, ConvIterAlgo
    from cumm.conv.main import (ConvAlgoParams, ConvFwdAndBwdInput,
                                gen_gemm_params)
    from cumm.gemm.algospec.core import GemmAlgo, TensorOp
    if not CUMM_HIP_BUILD:
        pytest.skip("HIP build only")
    for apv in [0, 1]:
        assert gen_gemm_params(ConvFwdAndBwdInput, (64, 64, 32), (32, 32, 32),
                               2, ConvIterAlgo.Optimized, 2,
                               ["s8,s8,s8,s32,f32"], NHWC, NHWC, NHWC,
                               GemmAlgo.Turing, TensorOp((16, 8, 16)),
                               access_per_vector=apv, is_nvrtc=True,
                               int8_inference=True, dynamic_mask=False) == []
    for algo, top in [(GemmAlgo.Volta, (8, 8, 4)), (GemmAlgo.Turing, (16, 8, 8)),
                      (GemmAlgo.Ampere, (16, 8, 16))]:
        p = ConvAlgoParams(2, ConvFwdAndBwdInput[0], ConvIterAlgo.Optimized,
                           (64, 64, 32), (32, 32, 32), 2,
                           "f16,f16,f16,f32,f32", NHWC, NHWC, NHWC, algo,
                           TensorOp(top), access_per_vector=0)
        assert p.skipped()


@pytest.mark.parametrize("algo_name", ["AmdMfma", "AmdWmma"])
def test_amd_tile_refused(algo_name):
    """AMD conv tiles whose global load thread map leaves part of the tile
    unloaded are refused when the kernel is generated."""
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.conv.bases import NHWC, ConvIterAlgo, ConvOpType
    from cumm.conv.main import ConvAlgoParams, gen_gemm_kernels
    from cumm.gemm.algospec.core import GemmAlgo, TensorOp
    if not CUMM_HIP_BUILD:
        pytest.skip("HIP build only")

    def gen(op_type, k):
        return gen_gemm_kernels(
            ConvAlgoParams(2, op_type, ConvIterAlgo.Optimized, (64, 64, k),
                           (32, 32, k), 2, "f16,f16,f16,f32,f32", NHWC, NHWC,
                           NHWC, GemmAlgo(algo_name), TensorOp((16, 16, 16))))

    for op_type in [ConvOpType.kForward, ConvOpType.kBackwardInput]:
        with pytest.raises(AssertionError, match="does not cover"):
            gen(op_type, 96)
        gen(op_type, 64)
