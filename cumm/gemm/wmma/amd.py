# SPDX-License-Identifier: Apache-2.0
"""Warp-level matrix multiply with AMD matrix instructions.

MFMA (CDNA, wave64): __builtin_amdgcn_mfma_f32_16x16x16{f16,bf16_1k}.
Lane l holds A[l % 16][4 * (l / 16) + i], B[4 * (l / 16) + i][l % 16] and
D[4 * (l / 16) + i][l % 16], i < 4.
"""

from typing import Tuple

import pccm

from cumm import dtypes
from cumm.common import TensorViewNVRTC
from cumm.gemm import bases

# device targets the generated instructions exist on
MFMA_ARCH_GUARD = ("defined(__gfx90a__) || defined(__gfx942__) || "
                   "defined(__gfx950__)")


class WarpMmaAmd(bases.WarpMma):
    """D[mi][nj] += A[mi] * B[nj] over the 16x16 blocks of a warp tile.
    A fragment: blocks_m x kpack, B fragment: blocks_n x kpack,
    C/D fragment: blocks_m x blocks_n x acc_per_block (block-row major).
    """
    def __init__(self, family: str, warp_tile_shape: Tuple[int, int, int],
                 dtype_ab: dtypes.DType, dtype_acc: dtypes.DType):
        super().__init__()
        self.add_dependency(TensorViewNVRTC)
        assert family == "mfma"
        assert dtype_ab in (dtypes.float16, dtypes.bfloat16)
        assert dtype_acc == dtypes.float32
        self.family = family
        self.dtype_ab = dtype_ab
        self.dtype_acc = dtype_acc
        self.blocks_m = warp_tile_shape[0] // 16
        self.blocks_n = warp_tile_shape[1] // 16
        self.inst_k = 16
        self.kpack = 4
        self.acc_per_block = 4
        self.arch_guard = MFMA_ARCH_GUARD
        self.fragment_a_t = f"tv::array<{dtype_ab}, {self.blocks_m * self.kpack}>"
        self.fragment_b_t = f"tv::array<{dtype_ab}, {self.blocks_n * self.kpack}>"
        self.fragment_c_t = (f"tv::array<{dtype_acc}, "
                             f"{self.blocks_m * self.blocks_n * self.acc_per_block}>")

    def min_arch(self):
        # selected by gfx target on HIP, never by compute capability
        return (1000, 0)

    def python_ctor(self):
        return self

    @pccm.cuda.member_function(name="operator()",
                               device=True,
                               forceinline=True)
    def call_operator(self):
        code = pccm.code()
        code.arg("D", f"{self.fragment_c_t}&")
        code.arg("A", f"{self.fragment_a_t} const &")
        code.arg("B", f"{self.fragment_b_t} const &")
        code.arg("C", f"{self.fragment_c_t} const &")
        if self.dtype_ab == dtypes.float16:
            elem = "_Float16"
            inst = "__builtin_amdgcn_mfma_f32_16x16x16f16"
        else:
            elem = "short"
            inst = "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k"
        k = self.kpack
        code.raw(f"""
        D = C;
        #if defined(__HIP_DEVICE_COMPILE__) && ({self.arch_guard})
        typedef {elem} operand_t __attribute__((ext_vector_type({k})));
        typedef float acc_t __attribute__((ext_vector_type({self.acc_per_block})));
        operand_t a[{self.blocks_m}];
        operand_t b[{self.blocks_n}];
        __builtin_memcpy(&a, &A, sizeof(a));
        __builtin_memcpy(&b, &B, sizeof(b));
        TV_PRAGMA_UNROLL
        for (int i = 0; i < {self.blocks_m}; ++i){{
            TV_PRAGMA_UNROLL
            for (int j = 0; j < {self.blocks_n}; ++j){{
                acc_t acc;
                __builtin_memcpy(&acc, &D[(i * {self.blocks_n} + j) * {self.acc_per_block}], sizeof(acc));
                acc = {inst}(a[i], b[j], acc, 0, 0, 0);
                __builtin_memcpy(&D[(i * {self.blocks_n} + j) * {self.acc_per_block}], &acc, sizeof(acc));
            }}
        }}
        #endif
        """)
        return code
