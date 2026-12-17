# SPDX-License-Identifier: Apache-2.0
"""a matmul written against the cuBLASLt API (hipBLASLt on HIP, through the
cublasLt.h shim), compared with numpy, for the type combinations spconv's
cuBLASLt matmul uses.

Set CUMM_TEST_BUILD_DIR to keep the built module between runs.
"""

import os
from pathlib import Path

import numpy as np
import pccm
import pytest

from ccimport import compat

from cumm.constants import CUMM_CPU_ONLY_BUILD, CUMM_HIP_BUILD

pytestmark = pytest.mark.skipif(CUMM_CPU_ONLY_BUILD,
                                reason="needs a GPU build of cumm")

# MSVC can't parse the hipBLASLt headers, so on Windows the files that include
# them are compiled as HIP by clang
_SUFFIX = ".cu" if CUMM_HIP_BUILD and compat.InWindows else ".cc"

_BUILD_ROOT = Path(
    os.getenv("CUMM_TEST_BUILD_DIR",
              str(Path(__file__).parent / "build" / "test_cublaslt")))


class CublasLtTest(pccm.Class):
    def __init__(self):
        super().__init__()
        from cumm.common import TensorView
        self.add_dependency(TensorView)
        from cumm.constants import CUMM_ROCM_PATH
        import_lib = None
        if CUMM_HIP_BUILD and compat.InWindows:
            # the Windows ROCm SDK has hipBLASLt's import library only as
            # libhipblaslt.dll.a, which link.exe reads by full path
            lib = CUMM_ROCM_PATH / "lib"
            if not (lib / "hipblaslt.lib").exists():
                import_lib = lib / "libhipblaslt.dll.a"
        if import_lib is not None:
            self.build_meta.add_ldflags("cl", f"\"{import_lib}\"")
        else:
            self.build_meta.add_libraries(
                "hipblaslt" if CUMM_HIP_BUILD else "cublasLt")
        self.add_include("cublasLt.h")

    @pccm.pybind.mark
    @pccm.static_function(impl_file_suffix=_SUFFIX)
    def matmul(self):
        """c = a @ b (b transposed if trans_b) for row-major a [m, k] and
        b [k, n] or [n, k], computed as the column-major c^T = b^T a^T.
        type_only creates the operation with the one-type (CUDA 10) form."""
        code = pccm.code()
        code.arg("a, b, c", "tv::Tensor")
        code.arg("trans_b, type_only", "bool")
        code.raw(f"""
        auto check = [](cublasStatus_t stat, const char* what) {{
            TV_ASSERT_RT_ERR(stat == CUBLAS_STATUS_SUCCESS, what, int(stat));
        }};
        auto blas_type = [](tv::DType dtype) {{
            return dtype == tv::float16 ? CUDA_R_16F : CUDA_R_32F;
        }};
        int64_t m = a.dim(0), k = a.dim(1);
        int64_t n = trans_b ? b.dim(0) : b.dim(1);
        bool half_math = a.dtype() == tv::float16 && c.dtype() == tv::float16;
        cudaDataType_t scale_type = half_math ? CUDA_R_16F : CUDA_R_32F;
        cublasComputeType_t compute = half_math ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        cublasLtHandle_t handle;
        check(cublasLtCreate(&handle), "create");
        cublasLtMatmulDesc_t op = NULL;
        if (type_only) {{
#if defined(__HIP_PLATFORM_AMD__)
            check(cublasLtMatmulDescCreate(&op, scale_type), "desc");
#else
            TV_THROW_RT_ERR("the one-type form is the CUDA 10 API");
#endif
        }} else {{
            check(cublasLtMatmulDescCreate(&op, compute, scale_type), "desc");
        }}
        cublasOperation_t trans_first = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t trans_second = CUBLAS_OP_N;
        check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA,
              &trans_first, sizeof(trans_first)), "transa");
        check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB,
              &trans_second, sizeof(trans_second)), "transb");
        cublasLtMatrixLayout_t desc_b = NULL, desc_a = NULL, desc_c = NULL;
        // column-major: b^T is n x k (ld n), or k x n transposed (ld k)
        check(cublasLtMatrixLayoutCreate(&desc_b, blas_type(b.dtype()),
              trans_b ? k : n, trans_b ? n : k, b.stride(0)), "layout b");
        check(cublasLtMatrixLayoutCreate(&desc_a, blas_type(a.dtype()), k, m,
              a.stride(0)), "layout a");
        check(cublasLtMatrixLayoutCreate(&desc_c, blas_type(c.dtype()), n, m,
              c.stride(0)), "layout c");
        cublasLtMatmulPreference_t pref = NULL;
        check(cublasLtMatmulPreferenceCreate(&pref), "pref");
        size_t workspace = 0;
        check(cublasLtMatmulPreferenceSetAttribute(pref,
              CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
              sizeof(workspace)), "pref workspace");
        cublasLtMatmulHeuristicResult_t heuristic = {{}};
        int found = 0;
        check(cublasLtMatmulAlgoGetHeuristic(handle, op, desc_b, desc_a,
              desc_c, desc_c, pref, 1, &heuristic, &found), "heuristic");
        if (found == 0) {{
            check(CUBLAS_STATUS_NOT_SUPPORTED, "no algorithm");
        }}
        int alpha[2], beta[2];
        if (half_math) {{
            *reinterpret_cast<__half*>(alpha) = __half(1.0f);
            *reinterpret_cast<__half*>(beta) = __half(0.0f);
        }} else {{
            *reinterpret_cast<float*>(alpha) = 1.0f;
            *reinterpret_cast<float*>(beta) = 0.0f;
        }}
        check(cublasLtMatmul(handle, op, alpha, b.const_raw_data(), desc_b,
              a.const_raw_data(), desc_a, beta, c.raw_data(), desc_c,
              c.raw_data(), desc_c, &heuristic.algo, nullptr, 0, 0), "matmul");
        check(cudaDeviceSynchronize() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
              : CUBLAS_STATUS_EXECUTION_FAILED, "sync");
        check(cublasLtMatmulPreferenceDestroy(pref), "destroy pref");
        check(cublasLtMatrixLayoutDestroy(desc_c), "destroy c");
        check(cublasLtMatrixLayoutDestroy(desc_a), "destroy a");
        check(cublasLtMatrixLayoutDestroy(desc_b), "destroy b");
        check(cublasLtMatmulDescDestroy(op), "destroy desc");
        check(cublasLtDestroy(handle), "destroy");
        """)
        return code


@pytest.fixture(scope="module")
def lib():
    from cumm.common import get_hip_build_kwargs
    cu = CublasLtTest()
    cu.namespace = "blaslt_test"
    mod = pccm.builder.build_pybind([cu],
                                    _BUILD_ROOT / "blaslt_test",
                                    build_dir=_BUILD_ROOT / "build",
                                    pybind_file_suffix=_SUFFIX,
                                    verbose=False,
                                    disable_anno=True,
                                    std="c++17",
                                    **get_hip_build_kwargs())
    return mod.blaslt_test.CublasLtTest


@pytest.mark.parametrize("type_only", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("dtypes", [("f16", "f16"), ("f32", "f32"),
                                    ("f16", "f32")])
def test_cublaslt_matmul(lib, dtypes, trans_b, type_only):
    from cumm import tensorview as tv
    from cumm.constants import CUMM_HIP_BUILD
    if type_only and not CUMM_HIP_BUILD:
        pytest.skip("the one-type form is the CUDA 10 API")
    from cumm import dtypes as cdt
    from gpu_utils import gen_data
    npdt = {"f16": np.float16, "f32": np.float32}
    din, dout = (npdt[d] for d in dtypes)
    rng = np.random.default_rng(0)
    m, n, k = 133, 70, 96
    # no f16 subnormals on HIP: gfx90a's f16 matrix instructions flush them
    dt = cdt.float16 if din == np.float16 else cdt.float32
    a = gen_data(rng, [m, k], dt)
    b = gen_data(rng, [n, k] if trans_b else [k, n], dt)
    c = tv.zeros([m, n], tv.float16 if dout == np.float16 else tv.float32, 0)
    lib.matmul(tv.from_numpy(a).cuda(), tv.from_numpy(b).cuda(), c, trans_b,
               type_only)
    bm = b.T if trans_b else b
    ref = a.astype(np.float64) @ bm.astype(np.float64)
    # f16 math rounds each product and sum to f16 at worst
    eps = 2.0**-11 if dtypes == ("f16", "f16") else 2.0**-24
    atol = 4 * eps * k + (2.0**-11 if dout == np.float16 else 0)
    np.testing.assert_allclose(c.cpu().numpy().astype(np.float64), ref,
                               rtol=0, atol=atol)
