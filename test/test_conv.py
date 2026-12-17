# SPDX-License-Identifier: Apache-2.0
"""GPU implicit-GEMM convolution tests: dense NHWC convolution (2D and 3D,
forward, backward input and backward weight) and the sparse mask iterators
used for sparse convolution, each compared with a numpy reference.

Set CUMM_TEST_BUILD_DIR to keep the built module between runs.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from cumm.constants import CUMM_CPU_ONLY_BUILD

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
        res += gen_gemm_params(ConvFwdAndBwdInput, (64, 64, 8), (32, 32, 8), ndim,
                               ConvIterAlgo.Optimized, 2,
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


def build_conv_module(params, name: str):
    import pccm
    from cumm.common import get_hip_build_kwargs
    from cumm.conv.main import ConvMainUnitTest
    cu = ConvMainUnitTest(params)
    cu.namespace = "cumm.conv.main"
    build_dir = _BUILD_ROOT / name
    return pccm.builder.build_pybind([cu],
                                     build_dir / name,
                                     build_dir=build_dir / "build",
                                     pybind_file_suffix=".cc",
                                     verbose=False,
                                     disable_anno=True,
                                     std="c++17",
                                     **get_hip_build_kwargs())


@pytest.fixture(scope="module")
def simt_lib():
    lib = build_conv_module(simt_conv_params(), "conv_simt")
    return lib.cumm.conv.main.ConvMainUnitTest


def _atol(desp, k, scale):
    from cumm import dtypes
    dtc = dtypes.get_dtype_from_tvdtype(desp.dtype_c)
    dtacc = dtypes.get_dtype_from_tvdtype(desp.dacc)
    scale = max(1.0, scale)
    eps_acc = 2.0**-11 if dtacc == dtypes.float16 else 2.0**-24
    eps_c = 2.0**-11 if dtc == dtypes.float16 else 2.0**-24
    return scale * (4 * eps_acc * np.sqrt(k) + 2 * eps_c)


def _iwo_dtypes(desp):
    """numpy dtypes of input, weight and output for a conv desp."""
    from cumm import dtypes
    from cumm.conv.bases import ConvOpType
    abc = [dtypes.get_npdtype(dtypes.get_dtype_from_tvdtype(d))
           for d in (desp.dtype_a, desp.dtype_b, desp.dtype_c)]
    op = ConvOpType(int(desp.op_type.value))
    if op == ConvOpType.kForward:
        return abc[0], abc[1], abc[2]
    elif op == ConvOpType.kBackwardInput:
        return abc[2], abc[1], abc[0]
    return abc[1], abc[2], abc[0]


def _dense_ref_fwd(x, w, pad, stride, dil):
    """x [N, *spatial, C], w [K, *ksize, C] -> [N, *out, K] in float64."""
    ndim = x.ndim - 2
    ksize = w.shape[1:-1]
    out_dims = [(x.shape[1 + i] + 2 * pad[i] - dil[i] * (ksize[i] - 1) - 1) //
                stride[i] + 1 for i in range(ndim)]
    xp = np.pad(x.astype(np.float64),
                [(0, 0)] + [(p, p) for p in pad] + [(0, 0)])
    out = np.zeros([x.shape[0], *out_dims, w.shape[0]], np.float64)
    wf = w.astype(np.float64)
    for kidx in np.ndindex(*ksize):
        sl = [slice(None)]
        for i in range(ndim):
            start = kidx[i] * dil[i]
            sl.append(slice(start, start + stride[i] * out_dims[i], stride[i]))
        sl.append(slice(None))
        patch = xp[tuple(sl)]
        out += patch @ wf[(slice(None), *kidx, slice(None))].T
    return out, out_dims


def run_dense_case(lib, desp, n, spatial, c, k, ksize, pad, stride, dil, seed):
    from cumm import tensorview as tv
    from cumm.conv.bases import ConvOpType
    rng = np.random.default_rng(seed)
    ndim = len(spatial)
    op = ConvOpType(int(desp.op_type.value))
    di, dw, do = _iwo_dtypes(desp)
    x = rng.uniform(-1, 1, size=[n, *spatial, c]).astype(di)
    w = rng.uniform(-1, 1, size=[k, *ksize, c]).astype(dw)
    ref_out, out_dims = _dense_ref_fwd(x, w, pad, stride, dil)
    dout = rng.uniform(-1, 1, size=ref_out.shape).astype(do)
    params = tv.gemm.ConvParams(ndim, desp.op_type)
    params.conv_algo_desp = desp
    params.padding = list(pad)
    params.stride = list(stride)
    params.dilation = list(dil)
    params.beta = 0.0
    params.split_k_slices = 1
    if op == ConvOpType.kForward:
        x_tv = tv.from_numpy(x).cuda()
        w_tv = tv.from_numpy(w).cuda()
        o_tv = tv.zeros(list(ref_out.shape), tv.float32 if do == np.float32 else tv.float16, 0)
        params.input, params.weight, params.output = x_tv, w_tv, o_tv
        res_tv, ref, red = o_tv, ref_out, c * int(np.prod(ksize))
    elif op == ConvOpType.kBackwardInput:
        # dx = conv_transpose(dout, w): built from the forward as a sum of
        # scattered products
        ref = np.zeros(x.shape, np.float64)
        xp_shape = [n] + [spatial[i] + 2 * pad[i] for i in range(ndim)] + [c]
        refp = np.zeros(xp_shape, np.float64)
        wf = w.astype(np.float64)
        for kidx in np.ndindex(*ksize):
            sl = [slice(None)]
            for i in range(ndim):
                start = kidx[i] * dil[i]
                sl.append(slice(start, start + stride[i] * out_dims[i], stride[i]))
            sl.append(slice(None))
            refp[tuple(sl)] += dout.astype(np.float64) @ wf[(slice(None), *kidx, slice(None))]
        ref = refp[tuple([slice(None)] + [slice(pad[i], pad[i] + spatial[i]) for i in range(ndim)] + [slice(None)])]
        x_tv = tv.zeros(list(x.shape), tv.float32 if di == np.float32 else tv.float16, 0)
        w_tv = tv.from_numpy(w).cuda()
        o_tv = tv.from_numpy(dout).cuda()
        params.input, params.weight, params.output = x_tv, w_tv, o_tv
        res_tv, red = x_tv, k * int(np.prod(ksize))
    else:
        xp = np.pad(x.astype(np.float64), [(0, 0)] + [(p, p) for p in pad] + [(0, 0)])
        ref = np.zeros(w.shape, np.float64)
        for kidx in np.ndindex(*ksize):
            sl = [slice(None)]
            for i in range(ndim):
                start = kidx[i] * dil[i]
                sl.append(slice(start, start + stride[i] * out_dims[i], stride[i]))
            sl.append(slice(None))
            patch = xp[tuple(sl)].reshape(-1, c)
            ref[(slice(None), *kidx, slice(None))] = dout.astype(np.float64).reshape(-1, k).T @ patch
        x_tv = tv.from_numpy(x).cuda()
        w_tv = tv.zeros(list(w.shape), tv.float32 if dw == np.float32 else tv.float16, 0)
        o_tv = tv.from_numpy(dout).cuda()
        params.input, params.weight, params.output = x_tv, w_tv, o_tv
        res_tv, red = w_tv, int(np.prod(ref_out.shape[:-1]))
    lib.implicit_gemm2(params)
    out = res_tv.cpu().numpy().astype(np.float64)
    np.testing.assert_allclose(out, ref, rtol=0,
                               atol=_atol(desp, red, np.abs(ref).max()),
                               err_msg=str(desp))


def test_dense_conv(simt_lib):
    lib = simt_lib
    count = 0
    for desp in lib.get_all_conv_algo_desp():
        if desp.mask_sparse:
            continue
        ndim = desp.ndim
        if ndim == 2:
            # the dense iterators decompose the GEMM row index with the
            # input dims (forward) or output dims (backward input), so only
            # size-preserving convolutions are tested.
            cases = [(2, [13, 17], 16, 24, [3, 3], [1, 1], [1, 1], [1, 1]),
                     (1, [20, 9], 32, 40, [3, 5], [1, 2], [1, 1], [1, 1])]
        else:
            cases = [(1, [7, 9, 6], 16, 24, [3, 3, 3], [1, 1, 1], [1, 1, 1],
                      [1, 1, 1])]
        for i, case in enumerate(cases):
            n, spatial, c, k, ksize, pad, stride, dil = case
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
    kv = len(offsets)
    pair = np.full([kv, num_points], -1, np.int32)
    for o, c in enumerate(coords):
        for kk, off in enumerate(offsets):
            nb = tuple(c[i] + off[i] - 1 for i in range(ndim))
            if nb in index:
                pair[kk, o] = index[nb]
    return pair


def _masks(pair):
    kv = pair.shape[0]
    mask = np.zeros([pair.shape[1]], np.uint32)
    for kk in range(kv):
        mask |= (pair[kk] >= 0).astype(np.uint32) << np.uint32(kk)
    return mask


def test_sparse_conv(simt_lib):
    from cumm import tensorview as tv
    from cumm.conv.bases import ConvOpType
    lib = simt_lib
    rng = np.random.default_rng(3)
    num_points = 3000
    pair = _subm_pairs(rng, num_points, 24, SPARSE_NDIM)
    kv = pair.shape[0]
    mask = _masks(pair)
    # the kernels read the masks in sorted order: mask_argsort gives the row
    # order, and mask holds the row masks permuted by it.
    argsort = np.argsort(mask, kind="stable")[::-1].astype(np.int32).copy()
    mask = mask[argsort]
    # backward input: the gradient of input i gathers from the outputs that
    # read i, which for submanifold pairs is the mirrored kernel offset.
    pair_bwd = pair[::-1].copy()
    mask_bwd = _masks(pair_bwd)
    argsort_bwd = np.argsort(mask_bwd, kind="stable")[::-1].astype(np.int32).copy()
    mask_bwd = mask_bwd[argsort_bwd]
    desps = [d for d in lib.get_all_conv_algo_desp() if d.mask_sparse]
    by_dtype = {}
    for d in desps:
        by_dtype.setdefault(d.dtype_a if ConvOpType(int(d.op_type.value)) != ConvOpType.kBackwardWeight else d.dtype_b, []).append(d)
    count = 0
    for _, group in by_dtype.items():
        fwd = [d for d in group if ConvOpType(int(d.op_type.value)) == ConvOpType.kForward]
        bwd = [d for d in group if ConvOpType(int(d.op_type.value)) == ConvOpType.kBackwardInput]
        wgrad = [d for d in group if ConvOpType(int(d.op_type.value)) == ConvOpType.kBackwardWeight]
        assert fwd and bwd and wgrad
        fwd, bwd, wgrad = fwd[0], bwd[0], wgrad[0]
        di, dw, do = _iwo_dtypes(fwd)
        tvd = tv.float32 if do == np.float32 else tv.float16
        for c, k in [(32, 64), (48, 40)]:
            x = rng.uniform(-1, 1, size=[num_points, c]).astype(di)
            w = rng.uniform(-1, 1, size=[k, kv, c]).astype(dw)
            dout = rng.uniform(-1, 1, size=[num_points, k]).astype(do)
            xf, wf, df = (a.astype(np.float64) for a in (x, w, dout))
            ref_fwd = np.zeros([num_points, k])
            ref_dx = np.zeros([num_points, c])
            ref_dw = np.zeros([k, kv, c])
            for kk in range(kv):
                valid = pair[kk] >= 0
                ref_fwd[valid] += xf[pair[kk][valid]] @ wf[:, kk].T
                ref_dw[:, kk] = df[valid].T @ xf[pair[kk][valid]]
                vb = pair_bwd[kk] >= 0
                ref_dx[vb] += df[pair_bwd[kk][vb]] @ wf[:, kk]
            pair_tv = tv.from_numpy(pair).cuda()
            mask_tv = tv.from_numpy(mask).cuda()
            argsort_tv = tv.from_numpy(argsort).cuda()
            mask_width = fwd.tile_shape[0]
            mask_out = tv.zeros([(num_points + mask_width - 1) // mask_width],
                                tv.uint32, 0)
            # forward, which also writes the per-tile masks backward weight uses
            x_tv = tv.from_numpy(x).cuda()
            w_tv = tv.from_numpy(w).cuda()
            o_tv = tv.zeros([num_points, k], tvd, 0)
            p = tv.gemm.ConvParams(SPARSE_NDIM, fwd.op_type)
            p.conv_algo_desp = fwd
            p.input, p.weight, p.output = x_tv, w_tv, o_tv
            p.mask, p.mask_argsort, p.indices = mask_tv, argsort_tv, pair_tv
            p.mask_output = mask_out
            p.mask_filter = 0xffffffff
            p.mask_width = mask_width
            p.beta = 0.0
            lib.implicit_gemm2(p)
            np.testing.assert_allclose(o_tv.cpu().numpy().astype(np.float64), ref_fwd, rtol=0,
                                       atol=_atol(fwd, c * kv, np.abs(ref_fwd).max()),
                                       err_msg=str(fwd))
            # backward weight
            dw_tv = tv.zeros([k, kv, c], tvd, 0)
            do_tv = tv.from_numpy(dout).cuda()
            p = tv.gemm.ConvParams(SPARSE_NDIM, wgrad.op_type)
            p.conv_algo_desp = wgrad
            p.input, p.weight, p.output = x_tv, dw_tv, do_tv
            p.mask, p.mask_argsort, p.indices = mask_out, argsort_tv, pair_tv
            p.mask_filter = 0xffffffff
            p.mask_width = mask_width
            p.split_k_slices = 1
            p.beta = 0.0
            lib.implicit_gemm2(p)
            np.testing.assert_allclose(dw_tv.cpu().numpy().astype(np.float64), ref_dw, rtol=0,
                                       atol=_atol(wgrad, num_points, np.abs(ref_dw).max()),
                                       err_msg=str(wgrad))
            # backward input
            dx_tv = tv.zeros([num_points, c], tvd, 0)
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
            np.testing.assert_allclose(dx_tv.cpu().numpy().astype(np.float64), ref_dx, rtol=0,
                                       atol=_atol(bwd, k * kv, np.abs(ref_dx).max()),
                                       err_msg=str(bwd))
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
