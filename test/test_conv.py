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


def test_int8_inference_conv():
    """int8 forward conv with the per-channel scale and bias epilogue: the
    results round to nearest even and saturate. The scalar epilogue clamps
    with fmaxf/fminf before converting, so a NaN scale gives -128, as on
    CUDA."""
    from cumm import tensorview as tv
    from cumm.conv.bases import NHWC, ConvIterAlgo
    from cumm.conv.main import ConvFwd, gen_gemm_params
    from cumm.gemm.algospec.core import GemmAlgo
    params = gen_gemm_params(ConvFwd, (64, 64, 32), (32, 32, 32), 2,
                             ConvIterAlgo.Optimized, 2, "s8,s8,s8,s32,f32",
                             NHWC, NHWC, NHWC, GemmAlgo.SimtDP4A, None,
                             int8_inference=True)
    lib = build_conv_module(params, "conv_int8")
    rng = np.random.default_rng(0)
    n, spatial, c, k, ksize = 1, [9, 11], 32, 64, [3, 3]
    x = rng.integers(-8, 9, size=[n, *spatial, c]).astype(np.int8)
    w = rng.integers(-8, 9, size=[k, *ksize, c]).astype(np.int8)
    # exact in fp32, so the rounding of the reference is the kernel's
    scale = rng.choice([0.0625, 0.125, 0.25, 0.5], size=[k]).astype(np.float32)
    scale[5] = np.nan
    bias = (rng.integers(-80, 81, size=[k]) * 0.25).astype(np.float32)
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
        p.bias = tv.from_numpy(bias).cuda()
        p.scale = tv.from_numpy(scale).cuda()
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
