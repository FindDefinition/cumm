# SPDX-License-Identifier: Apache-2.0
"""GPU GEMM tests: build a set of prebuilt kernels and compare every kernel
with a numpy reference, for plain, transposed, split-K and gather/scatter
(shuffle) problems with sizes that are not tile multiples.

Set CUMM_TEST_BUILD_DIR to keep the built module between runs.
"""

import os
from pathlib import Path
from typing import List

import numpy as np
import pytest

from cumm.constants import CUMM_CPU_ONLY_BUILD
from gpu_utils import (assert_rounded_output, from_tv, gen_data,
                       rounding_atol, to_tv)

pytestmark = pytest.mark.skipif(CUMM_CPU_ONLY_BUILD,
                                reason="needs a GPU build of cumm")

_BUILD_ROOT = Path(
    os.getenv("CUMM_TEST_BUILD_DIR",
              str(Path(__file__).parent / "build" / "test_gemm")))


def _simt_params():
    from cumm.gemm import kernel
    from cumm.gemm.main import (GemmAlgoParams, gen_gemm_params,
                                gen_shuffle_params)
    res = []
    for ds in ["f32,f32,f32,f32,f32", "f16,f16,f16,f32,f32",
               "f16,f16,f16,f16,f16"]:
        res += gen_gemm_params((64, 64, 8) if ds.startswith("f32") else
                               (64, 64, 16), (32, 32, 8), 2, ds,
                               kernel.GemmAlgo.Simt, None)
    for ta in [False, True]:
        res.append(
            GemmAlgoParams((128, 128, 8), (32, 64, 8), 2,
                           "f32,f32,f32,f32,f32", ta, False, False,
                           kernel.GemmAlgo.Simt, None, splitk_serial=True))
    for ds in ["s8,s8,s32,s32,s32", "s8,s8,s8,s32,s32", "s8,s8,s8,s32,f32"]:
        res += gen_gemm_params((64, 64, 32), (32, 32, 32), 2, ds,
                               kernel.GemmAlgo.SimtDP4A, None)
    res += gen_shuffle_params((64, 128, 8), (32, 64, 8),
                              ["f32,f32,f32,f32,f32"], 2,
                              kernel.GemmAlgo.Simt, None)
    res += gen_shuffle_params((64, 64, 16), (32, 32, 8),
                              ["f16,f16,f16,f32,f32"], 2,
                              kernel.GemmAlgo.Simt, None)
    return res


def build_gemm_module(params, name: str):
    import pccm
    from cumm.common import get_hip_build_kwargs
    from cumm.gemm.main import GemmMainUnitTest
    cu = GemmMainUnitTest(params)
    # a namespace per module: pybind11 refuses two modules binding the same
    # C++ type in one process.
    cu.namespace = f"gemm_test.{name}"
    build_dir = _BUILD_ROOT / name
    lib = pccm.builder.build_pybind([cu],
                                     build_dir / name,
                                     build_dir=build_dir / "build",
                                     pybind_file_suffix=".cc",
                                     verbose=False,
                                     disable_anno=True,
                                     std="c++17",
                                     **get_hip_build_kwargs())
    return getattr(lib.gemm_test, name).GemmMainUnitTest


@pytest.fixture(scope="module")
def simt_lib():
    params = _simt_params()
    lib = build_gemm_module(params, "gemm_simt")
    return lib, params


def run_gemm_case(lib, desp, m, n, k, split_k_slices=1, seed=0, alpha=1.0,
                  c_init=0):
    from cumm import dtypes
    from cumm import tensorview as tv
    rng = np.random.default_rng(seed)
    dta = dtypes.get_dtype_from_tvdtype(desp.dtype_a)
    dtc = dtypes.get_dtype_from_tvdtype(desp.dtype_c)
    dtacc = dtypes.get_dtype_from_tvdtype(desp.dacc)
    dtb = dtypes.get_dtype_from_tvdtype(desp.dtype_b)
    npc = np.float32 if dtc == dtypes.bfloat16 else dtypes.get_npdtype(dtc)
    shuffle = desp.shuffle_type
    ShuffleStrideType = tv.gemm.ShuffleStrideType
    if dta == dtypes.int8:
        # an int8 output saturates often with the wider range
        high = 9 if dtc == dtypes.int8 else 3
        def gen(shape):
            return rng.integers(-high + 1, high, size=shape).astype(np.int8)
    else:
        def gen(shape):
            return gen_data(rng, shape, dta)
    keep = []
    params = tv.gemm.GemmParams()
    params.algo_desp = desp
    params.split_k_slices = split_k_slices
    if shuffle == ShuffleStrideType.ShuffleAC:
        rows = m + 37
        a = gen([rows, k])
        b = gen([n, k]) if desp.trans_b else gen([k, n])
        a_inds = rng.permutation(rows)[:m].astype(np.int32)
        c_inds = rng.permutation(rows)[:m].astype(np.int32)
        bm = b.T if desp.trans_b else b
        ref_rows = a[a_inds].astype(np.float64) @ bm.astype(np.float64)
        c = np.full([rows, n], c_init, dtype=npc)
        ref = np.zeros([rows, n])
        ref[c_inds] = ref_rows
        keep += [a_inds, c_inds]
        params.a_inds = tv.from_numpy(a_inds).cuda()
        params.c_inds = tv.from_numpy(c_inds).cuda()
    elif shuffle == ShuffleStrideType.ShuffleAB:
        # wgrad-like: C[k_a, k_b] = A[a_inds].T @ B[b_inds]
        rows = k + 29
        a = gen([rows, m])
        b = gen([rows, n])
        a_inds = rng.permutation(rows)[:k].astype(np.int32)
        b_inds = rng.permutation(rows)[:k].astype(np.int32)
        ref = a[a_inds].T.astype(np.float64) @ b[b_inds].astype(np.float64)
        c = np.full([m, n], c_init, dtype=npc)
        keep += [a_inds, b_inds]
        params.a_inds = tv.from_numpy(a_inds).cuda()
        params.b_inds = tv.from_numpy(b_inds).cuda()
    else:
        a = gen([k, m]) if desp.trans_a else gen([m, k])
        b = gen([n, k]) if desp.trans_b else gen([k, n])
        am = a.T if desp.trans_a else a
        bm = b.T if desp.trans_b else b
        ref = am.astype(np.float64) @ bm.astype(np.float64)
        c = np.full([m, n], c_init, dtype=npc)
    keep += [a, b, c]
    a_tv = to_tv(a, dta)
    b_tv = to_tv(b, dtb)
    c_tv = to_tv(c, dtc)
    params.a = a_tv
    params.b = b_tv
    params.c = c_tv
    params.alpha = alpha
    params.beta = 0.0
    if desp.split_k_serial and split_k_slices > 1:
        ws = desp.query_workspace_size(m, n, k, split_k_slices)
        params.workspace = tv.zeros([ws], tv.uint8, 0)
    lib.matmul2(params)
    lib.device_synchronize()
    out = from_tv(c_tv, dtc).astype(np.float64)
    if dta == dtypes.int8:
        dtcomp = dtypes.get_dtype_from_tvdtype(desp.dcomp)
        if dtcomp == dtypes.float32:
            ref = ref.astype(np.float32) * np.float32(alpha)
        if dtc == dtypes.int8:
            # the epilogue clamps with fmaxf/fminf (NaN gives -128), then
            # converts to nearest even
            ref = np.fmin(np.fmax(ref, -128), 127)
        ref = np.rint(ref)
        np.testing.assert_array_equal(out, ref, err_msg=str(desp))
        return
    ref = ref * alpha
    atol = rounding_atol(dtc, dtacc, k, np.abs(ref).max())
    np.testing.assert_allclose(out, ref, rtol=0, atol=atol,
                               err_msg=str(desp))
    if (dtc in (dtypes.float16, dtypes.bfloat16) and dtacc == dtypes.float32
            and split_k_slices == 1):
        assert_rounded_output(out, ref, dtc, dtacc, k, str(desp))


def test_simt_all_kernels(simt_lib):
    lib, _ = simt_lib
    desps = lib.get_all_algo_desp()
    assert len(desps) > 0
    for desp in desps:
        count = 0
        for m, n, k in [(129, 67, 77), (1000, 130, 264), (128, 64, 256)]:
            if not desp.supported(m, n, k):
                continue
            run_gemm_case(lib, desp, m, n, k)
            count += 1
        assert count > 0, str(desp)


def test_simt_int8_output_fp32_epilogue(simt_lib):
    """an int8 output from an fp32 epilogue: scaled values round to nearest
    even and saturate; NaN is clamped to -128 by the epilogue's fmaxf, as
    on CUDA."""
    from cumm import dtypes
    lib, _ = simt_lib
    count = 0
    for desp in lib.get_all_algo_desp():
        if (dtypes.get_dtype_from_tvdtype(desp.dtype_c) != dtypes.int8 or
                dtypes.get_dtype_from_tvdtype(desp.dcomp) != dtypes.float32):
            continue
        m, n, k = 128, 64, 256
        assert desp.supported(m, n, k), str(desp)
        run_gemm_case(lib, desp, m, n, k, alpha=0.37)
        run_gemm_case(lib, desp, m, n, k, alpha=float("nan"), c_init=7)
        count += 1
    assert count > 0


def test_simt_split_k(simt_lib):
    lib, _ = simt_lib
    count = 0
    for desp in lib.get_all_algo_desp():
        if not desp.split_k_serial:
            continue
        run_gemm_case(lib, desp, 200, 136, 1024, split_k_slices=4)
        count += 1
    assert count > 0


def _device_algos():
    from cumm import tensorview as tv
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.gemm.algospec.core import get_available_algo_str_from_gfx
    if not CUMM_HIP_BUILD:
        return []
    return get_available_algo_str_from_gfx(tv.get_device_arch())


def _matrix_params(algo):
    from cumm.gemm import kernel
    from cumm.gemm.algospec.core import TensorOp
    from cumm.gemm.main import (GemmAlgoParams, gen_gemm_params,
                                gen_shuffle_params)
    top = TensorOp((16, 16, 16))
    res = []
    for ds in ["f16,f16,f16,f32,f32", "f16,f16,f32,f32,f32",
               "bf16,bf16,bf16,f32,f32", "bf16,bf16,f32,f32,f32"]:
        res += gen_gemm_params((64, 64, 32), (32, 32, 32), 2, ds, algo, top)
    for ds in ["f16,f16,f16,f32,f32", "f16,f16,f32,f32,f32"]:
        res += gen_gemm_params((128, 128, 32), (64, 64, 32), 2, ds, algo, top)
    for ds in ["bf16,bf16,bf16,f32,f32", "bf16,bf16,f32,f32,f32"]:
        res += gen_gemm_params((128, 64, 32), (64, 32, 32), 2, ds, algo, top)
    for ta in [False, True]:
        res.append(
            GemmAlgoParams((64, 64, 32), (32, 32, 32), 2,
                           "f16,f16,f16,f32,f32", ta, False, False, algo, top,
                           splitk_serial=True))
    res += gen_shuffle_params((64, 64, 32), (32, 32, 32),
                              ["f16,f16,f16,f32,f32", "bf16,bf16,bf16,f32,f32"],
                              2, algo, top)
    if algo == kernel.GemmAlgo.AmdWmma:
        # tile K 64 takes two 32-K steps on gfx1250 (four 16-K steps on
        # gfx11 and gfx12)
        for ds, ta, tb in [("f16,f16,f16,f32,f32", False, False),
                           ("f16,f16,f16,f32,f32", True, True),
                           ("bf16,bf16,f32,f32,f32", False, True)]:
            res.append(
                GemmAlgoParams((64, 64, 64), (32, 32, 64), 2, ds, ta, tb,
                               False, algo, top))
    return res


@pytest.mark.parametrize("algo_name", ["AmdMfma", "AmdWmma"])
def test_matrix_instruction_kernels(algo_name):
    """the AMD matrix-instruction family the device supports."""
    from cumm.gemm import kernel
    if algo_name not in _device_algos():
        pytest.skip(f"device has no {algo_name}")
    algo = kernel.GemmAlgo(algo_name)
    lib = build_gemm_module(_matrix_params(algo),
                            f"gemm_{algo_name.lower()}")
    desps = lib.get_all_algo_desp()
    assert len(desps) > 0
    for desp in desps:
        count = 0
        for m, n, k in [(136, 72, 96), (1000, 136, 264)]:
            if not desp.supported(m, n, k):
                continue
            run_gemm_case(lib, desp, m, n, k)
            count += 1
        assert count > 0, str(desp)
        if desp.split_k_serial:
            run_gemm_case(lib, desp, 200, 136, 1024, split_k_slices=4)


def test_hip_smem_limit():
    """a HIP block can use at most 64 KiB of shared memory, so the parameter
    generators and the kernel module leave out kernels that need more; they
    would fail at launch."""
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.gemm import kernel
    from cumm.gemm.algospec.core import TensorOp
    from cumm.gemm.main import (GemmAlgoParams, GemmMainUnitTest,
                                gen_gemm_kernels, gen_gemm_params)
    if not CUMM_HIP_BUILD:
        pytest.skip("HIP build only")
    limit = 64 << 10
    # f32 SIMT 128x128x32: 65792 bytes with A row-major, 65536 transposed
    simt = [
        GemmAlgoParams((128, 128, 32), (32, 64, 32), 2, "f32,f32,f32,f32,f32",
                       ta, False, False, kernel.GemmAlgo.Simt)
        for ta in [False, True]
    ]
    assert [gen_gemm_kernels(p).smem_size for p in simt] == [65792, limit]
    assert [p.skipped() for p in simt] == [True, False]
    mfma = GemmAlgoParams((128, 128, 64), (64, 64, 64), 2,
                          "f16,f16,f16,f32,f32", False, False, False,
                          kernel.GemmAlgo.AmdMfma, TensorOp((16, 16, 16)))
    assert gen_gemm_kernels(mfma).smem_size > limit
    assert mfma.skipped()
    gen = gen_gemm_params((128, 128, 32), (32, 64, 32), 2,
                          "f32,f32,f32,f32,f32", kernel.GemmAlgo.Simt, None)
    # 65792, 66048, 65536 and 65792 bytes for the four transposes
    assert [(p.trans_a, p.trans_b) for p in gen] == [(True, False)]
    names = GemmMainUnitTest(simt + [mfma]).ker_names
    assert names == [gen_gemm_kernels(simt[1]).get_algo_name()]
    with pytest.raises(ValueError, match="shared memory"):
        GemmMainUnitTest([simt[0], mfma])


@pytest.mark.parametrize("algo_name", ["AmdMfma", "AmdWmma"])
def test_amd_tile_refused(algo_name):
    """AMD tiles the block pipeline or the global load thread maps cannot
    handle are refused when the kernel is generated."""
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.gemm import kernel
    from cumm.gemm.algospec.core import TensorOp
    from cumm.gemm.main import GemmAlgoParams, gen_gemm_kernels
    if not CUMM_HIP_BUILD:
        pytest.skip("HIP build only")

    def gen(m, n, k, ta=False, tb=False):
        return gen_gemm_kernels(
            GemmAlgoParams((m, n, k), (32, 32, k), 2, "f16,f16,f16,f32,f32",
                           ta, tb, False, kernel.GemmAlgo(algo_name),
                           TensorOp((16, 16, 16))))

    for k in [16, 48]:
        with pytest.raises(AssertionError, match="multiple of 32"):
            gen(64, 64, k)
    # 12, 20 or 24 threads of 16-byte loads along K do not divide the
    # 32-thread rows of the load warp
    for k in [96, 160, 192]:
        for ta, tb in [(False, False), (True, True)]:
            with pytest.raises(AssertionError, match="does not cover"):
                gen(64, 64, k, ta, tb)
    for k in [32, 64, 128]:
        gen(64, 64, k)
