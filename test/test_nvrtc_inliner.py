# SPDX-License-Identifier: Apache-2.0
"""Inline runtime-compiled kernels (NVRTCInlineBuilder) with captured
tensors, scalars and small arrays."""

import numpy as np
import pytest

from cumm.constants import CUMM_CPU_ONLY_BUILD

pytestmark = pytest.mark.skipif(CUMM_CPU_ONLY_BUILD,
                                reason="needs a GPU build of cumm")


def test_inliner_kernel_1d():
    from cumm import tensorview as tv
    from cumm.common import TensorViewArrayLinalg, TensorViewNVRTCHashKernel
    from cumm.constants import PACKAGE_ROOT
    from cumm.inliner import NVRTCInlineBuilder
    inliner = NVRTCInlineBuilder(
        [TensorViewNVRTCHashKernel, TensorViewArrayLinalg],
        root=PACKAGE_ROOT.parent,
        std="c++17")
    n = 10000
    a_np = np.random.default_rng(0).uniform(-1, 1, size=[n]).astype(np.float32)
    a = tv.from_numpy(a_np).cuda()
    out = tv.zeros([n], tv.float32, 0)
    scale = 3.0
    offsets = np.array([1.0, 2.0, 4.0], np.float32)
    inliner.kernel_1d("inliner_axpy", n, 0, f"""
    namespace op = tv::arrayops;
    auto off = $offsets;
    $out[i] = $a[i] * $scale + off.op<op::sum>();
    """)
    np.testing.assert_allclose(out.cpu().numpy(), a_np * 3.0 + 7.0,
                               rtol=1e-6, atol=1e-6)
    attrs = inliner.get_nvrtc_kernel_attrs("inliner_axpy")
    assert attrs["max_threads_per_block"] > 0
