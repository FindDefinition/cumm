# SPDX-License-Identifier: Apache-2.0
"""Warp-level matrix multiply with AMD matrix instructions.

MFMA (CDNA, wave64): __builtin_amdgcn_mfma_f32_16x16x16{f16,bf16_1k}.
Lane l holds A[l % 16][4 * (l / 16) + i], B[4 * (l / 16) + i][l % 16] and
D[4 * (l / 16) + i][l % 16], i < 4.

WMMA (wave32), one kernel for both layouts, chosen per device pass. Lane l
holds A row l % 16 and B column l % 16. Layouts as AMD's matrix instruction
calculator gives them:
gfx11 (__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32): operand element i
holds K = i, i < 16, and D[2i + l / 16][l % 16], i < 8.
gfx12 (..._w32_gfx12): operand element i holds
K = 8 * (i / 4) + 4 * (l / 16) + i % 4, i < 8, and D[8 * (l / 16) + i][l % 16].
The kernels load K = 8 * (l / 16) + i into element i of both A and B instead
(rocWMMA's order); the product only needs A and B to agree on which K each
element holds, so any order shared by both gives the same D.
gfx1250 (__builtin_amdgcn_wmma_f32_16x16x32_{f16,bf16}, not in the
calculator): 16 operand elements per lane, paired between A and B by lane
half and element as on gfx12, and D as on gfx12. When the tile K is a
multiple of 64, one instruction covers a 32-K step: elements 0-7 hold
K = 8 * (l / 16) + i and elements 8-15 hold K = 16 + 8 * (l / 16) + i, so the
warp takes half as many K steps as on gfx11 and gfx12 (k_steps). Otherwise
elements 8-15 are zero and each instruction covers one 16-K step: the block
pipeline needs an even number of steps, at least two, per tile.
"""

from typing import Tuple

import pccm

from cumm import dtypes
from cumm.common import TensorViewNVRTC
from cumm.gemm import bases
from cumm.gemm.algospec.core import (AMD_WMMA_GFX11, AMD_WMMA_GFX12,
                                     AMD_WMMA_GFX1250, amd_target_guard)

# device targets the generated instructions exist on
MFMA_ARCH_GUARD = ("defined(__gfx90a__) || defined(__gfx942__) || "
                   "defined(__gfx950__)")
WMMA_ARCH_GUARD = amd_target_guard(AMD_WMMA_GFX11 + AMD_WMMA_GFX12 +
                                   AMD_WMMA_GFX1250)
# device pass of a target with the gfx12 WMMA operand and D layout
WMMA_GFX12_GUARD = amd_target_guard(AMD_WMMA_GFX12 + AMD_WMMA_GFX1250)
# device pass of a target with the 16x16x32 WMMA instructions
WMMA_K32_GUARD = amd_target_guard(AMD_WMMA_GFX1250)


class WarpMmaAmd(bases.WarpMma):
    """D[mi][nj] += A[mi] * B[nj] over the 16x16 blocks of a warp tile.
    A fragment: blocks_m x kpack, B fragment: blocks_n x kpack,
    C/D fragment: blocks_m x blocks_n x acc_per_block (block-row major).
    """
    def __init__(self, family: str, warp_tile_shape: Tuple[int, int, int],
                 dtype_ab: dtypes.DType, dtype_acc: dtypes.DType,
                 tile_k: int):
        super().__init__()
        self.add_dependency(TensorViewNVRTC)
        assert family in ("mfma", "wmma")
        assert dtype_ab in (dtypes.float16, dtypes.bfloat16)
        assert dtype_acc == dtypes.float32
        self.family = family
        self.dtype_ab = dtype_ab
        self.dtype_acc = dtype_acc
        self.blocks_m = warp_tile_shape[0] // 16
        self.blocks_n = warp_tile_shape[1] // 16
        self.inst_k = 16
        self.tile_k = tile_k
        # gfx1250 steps K by 32 when that still gives an even number of
        # steps per tile
        self.k32_step = family == "wmma" and tile_k % 64 == 0
        if family == "mfma":
            self.kpack = 4
            self.acc_per_block = 4
            self.arch_guard = MFMA_ARCH_GUARD
        else:
            # room for 16 operand values: gfx11's, or gfx1250's in a 32-K
            # step; gfx12 uses the first 8
            self.kpack = 16
            self.acc_per_block = 8
            self.arch_guard = WMMA_ARCH_GUARD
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
        elem = "_Float16" if self.dtype_ab == dtypes.float16 else "short"
        if self.family == "wmma":
            return self._call_wmma(code, elem)
        if self.dtype_ab == dtypes.float16:
            inst = "__builtin_amdgcn_mfma_f32_16x16x16f16"
        else:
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

    def _call_wmma(self, code: pccm.FunctionCode, elem: str):
        name = "f16" if self.dtype_ab == dtypes.float16 else "bf16"
        # the gfx11 and gfx12 bf16 builtins take short vectors, the 16x16x32
        # one __bf16 vectors
        k32_elem = "_Float16" if self.dtype_ab == dtypes.float16 else "__bf16"
        acc = self.acc_per_block
        k32_operand = 16 if self.k32_step else 8
        if self.k32_step:
            k32_call = (f"c = __builtin_amdgcn_wmma_f32_16x16x32_{name}("
                        "false, a[i], false, b[j], (short)0, c, false, false);")
        else:
            k32_call = f"""const operand_t zero = {{}};
                c = __builtin_amdgcn_wmma_f32_16x16x32_{name}(false,
                    __builtin_shufflevector(a[i], zero, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                    false,
                    __builtin_shufflevector(b[j], zero, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                    (short)0, c, false, false);"""
        code.raw(f"""
        D = C;
        #if defined(__HIP_DEVICE_COMPILE__) && ({self.arch_guard})
        #if {WMMA_K32_GUARD}
        constexpr int kOperand = {k32_operand};
        typedef {k32_elem} elem_t;
        #elif {WMMA_GFX12_GUARD}
        constexpr int kOperand = 8;
        typedef {elem} elem_t;
        #else
        constexpr int kOperand = 16;
        typedef {elem} elem_t;
        #endif
        typedef elem_t operand_t __attribute__((ext_vector_type(kOperand)));
        typedef float acc_t __attribute__((ext_vector_type({acc})));
        operand_t a[{self.blocks_m}];
        operand_t b[{self.blocks_n}];
        TV_PRAGMA_UNROLL
        for (int i = 0; i < {self.blocks_m}; ++i){{
            __builtin_memcpy(&a[i], &A[i * {self.kpack}], sizeof(operand_t));
        }}
        TV_PRAGMA_UNROLL
        for (int j = 0; j < {self.blocks_n}; ++j){{
            __builtin_memcpy(&b[j], &B[j * {self.kpack}], sizeof(operand_t));
        }}
        TV_PRAGMA_UNROLL
        for (int i = 0; i < {self.blocks_m}; ++i){{
            TV_PRAGMA_UNROLL
            for (int j = 0; j < {self.blocks_n}; ++j){{
                acc_t c;
                __builtin_memcpy(&c, &D[(i * {self.blocks_n} + j) * {acc}], sizeof(c));
        #if {WMMA_K32_GUARD}
                {k32_call}
        #elif {WMMA_GFX12_GUARD}
                c = __builtin_amdgcn_wmma_f32_16x16x16_{name}_w32_gfx12(a[i], b[j], c);
        #else
                c = __builtin_amdgcn_wmma_f32_16x16x16_{name}_w32(a[i], b[j], c);
        #endif
                __builtin_memcpy(&D[(i * {self.blocks_n} + j) * {acc}], &c, sizeof(c));
            }}
        }}
        #endif
        """)
        return code


class WarpWmmaAmd(WarpMmaAmd):
    """WMMA: the number of warp K steps per tile depends on the device pass."""
    def __init__(self, warp_tile_shape: Tuple[int, int, int],
                 dtype_ab: dtypes.DType, dtype_acc: dtypes.DType,
                 tile_k: int):
        super().__init__("wmma", warp_tile_shape, dtype_ab, dtype_acc, tile_k)
        # pccm records dependencies per class, as it does functions
        self.add_dependency(TensorViewNVRTC)

    # pccm collects the functions a class defines itself
    @pccm.cuda.member_function(name="operator()",
                               device=True,
                               forceinline=True)
    def call_operator(self):
        return super().call_operator()

    @pccm.cuda.static_function(host=True,
                               device=True,
                               forceinline=True,
                               constexpr=True)
    def k_steps(self):
        code = pccm.code()
        if self.k32_step:
            code.raw(f"""
            #if {WMMA_K32_GUARD}
            return {self.tile_k // 32};
            #else
            return {self.tile_k // self.inst_k};
            #endif
            """)
        else:
            code.raw(f"return {self.tile_k // self.inst_k};")
        return code.ret("int")
