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
    res += gen_gemm_params((64, 64, 32), (32, 32, 32), 2, "s8,s8,s32,s32,s32",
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
    cu.namespace = "cumm.gemm.main"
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
    params = _simt_params()
    lib = build_gemm_module(params, "gemm_simt")
    return lib.cumm.gemm.main.GemmMainUnitTest, params


def _atol(dtype_c, dtype_acc, k, scale):
    """absolute tolerance from the rounding of the accumulator and output.
    scale is max |reference|; a wrong kernel misses by about scale.
    """
    from cumm import dtypes
    scale = max(1.0, scale)
    eps_acc = 2.0**-11 if dtype_acc == dtypes.float16 else 2.0**-24
    eps_c = 2.0**-11 if dtype_c == dtypes.float16 else 2.0**-24
    return scale * (4 * eps_acc * np.sqrt(k) + 2 * eps_c)


def run_gemm_case(lib, desp, m, n, k, split_k_slices=1, seed=0):
    from cumm import dtypes
    from cumm import tensorview as tv
    rng = np.random.default_rng(seed)
    dta = dtypes.get_dtype_from_tvdtype(desp.dtype_a)
    dtc = dtypes.get_dtype_from_tvdtype(desp.dtype_c)
    dtacc = dtypes.get_dtype_from_tvdtype(desp.dacc)
    npa = dtypes.get_npdtype(dta)
    npc = dtypes.get_npdtype(dtc)
    shuffle = desp.shuffle_type
    ShuffleStrideType = tv.gemm.ShuffleStrideType
    if dta == dtypes.int8:
        def gen(shape):
            return rng.integers(-2, 3, size=shape).astype(np.int8)
    else:
        def gen(shape):
            return rng.uniform(-1, 1, size=shape).astype(npa)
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
        c = np.zeros([rows, n], dtype=npc)
        ref = c.astype(np.float64)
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
        c = np.zeros([m, n], dtype=npc)
        keep += [a_inds, b_inds]
        params.a_inds = tv.from_numpy(a_inds).cuda()
        params.b_inds = tv.from_numpy(b_inds).cuda()
    else:
        a = gen([k, m]) if desp.trans_a else gen([m, k])
        b = gen([n, k]) if desp.trans_b else gen([k, n])
        am = a.T if desp.trans_a else a
        bm = b.T if desp.trans_b else b
        ref = am.astype(np.float64) @ bm.astype(np.float64)
        c = np.zeros([m, n], dtype=npc)
    keep += [a, b, c]
    a_tv = tv.from_numpy(a).cuda()
    b_tv = tv.from_numpy(b).cuda()
    c_tv = tv.from_numpy(c).cuda()
    params.a = a_tv
    params.b = b_tv
    params.c = c_tv
    if desp.split_k_serial and split_k_slices > 1:
        ws = desp.query_workspace_size(m, n, k, split_k_slices)
        params.workspace = tv.zeros([ws], tv.uint8, 0)
    lib.matmul2(params)
    lib.device_synchronize()
    out = c_tv.cpu().numpy().astype(np.float64)
    if dta == dtypes.int8:
        atol = 0
    else:
        atol = _atol(dtc, dtacc, k, np.abs(ref).max())
    np.testing.assert_allclose(out, ref, rtol=0, atol=atol,
                               err_msg=str(desp))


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


def test_simt_split_k(simt_lib):
    lib, _ = simt_lib
    count = 0
    for desp in lib.get_all_algo_desp():
        if not desp.split_k_serial:
            continue
        run_gemm_case(lib, desp, 200, 136, 1024, split_k_slices=4)
        count += 1
    assert count > 0
