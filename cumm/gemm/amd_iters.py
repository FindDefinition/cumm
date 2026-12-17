# SPDX-License-Identifier: Apache-2.0
"""Shared memory and warp iterators for the AMD matrix-instruction kernels.

Shared memory holds A as [M][K] and B as [N][K] with K contiguous, the
pipeline stages side by side along K, so one lane reads its operand (a few
consecutive K values of one row) with a single vector load. The global
memory iterators are the regular mask tile iterators; when the global
operand is contiguous in M (A) or N (B), the store transposes.
"""

import pccm

from cumm import dtypes
from cumm.common import GemmBasicKernel, TensorViewNVRTC
from cumm.gemm import bases, thread_map
from cumm.gemm.core import MetaArray, seq
from cumm.gemm.wmma.amd import WMMA_GFX12_GUARD, WMMA_K32_GUARD


def amd_smem_ld(tile_k: int, num_stage: int, dtype: dtypes.DType) -> int:
    """row length (elements) of a [rows][K] shared memory operand. The 16
    byte padding keeps rows aligned for vector access and spreads the rows
    read by one instruction over the banks.
    """
    return tile_k * num_stage + 16 // dtype.itemsize()


class AmdSmemIterator(bases.GemmSmemIterator):
    """stores a global memory fragment into a [rows][K] shared tile.

    Args:
        input_tile_shape: (strided, contiguous) shape of the global tile.
        k_contig: the contiguous dim of the global tile is K.
    """
    def __init__(self, dtype: dtypes.DType,
                 tmap: thread_map.PitchLinearWarpRaked,
                 input_tile_shape: MetaArray[int],
                 sub_tile_shape: MetaArray[int], k_contig: bool, rows: int,
                 tile_k: int, num_stage: int):
        self.tmap = tmap
        self.input_tile_shape = input_tile_shape
        self.sub_tile_shape = sub_tile_shape
        self.k_contig = k_contig
        self.rows = rows
        self.tile_k = tile_k
        self.num_stage = num_stage
        self.vec = sub_tile_shape[1]
        self.iterations = tmap.iterations
        self.delta = tmap.delta
        element_count = self.iterations.prod() * sub_tile_shape.prod()
        super().__init__(dtype, element_count, self.vec,
                         dtype.itemsize() * self.vec)
        self.add_dependency(TensorViewNVRTC, GemmBasicKernel)
        self.add_param_class("tmap", tmap, "ThreadMap")
        self.ld = amd_smem_ld(tile_k, num_stage, dtype)
        self.add_member("pointer_", self.pointer)
        self.add_member("k_offset_", "int")

    def get_smem_vis_shape(self) -> MetaArray[int]:
        return seq(self.rows, self.ld)

    @pccm.cuda.constructor(device=True, forceinline=True)
    def ctor(self):
        code = pccm.code()
        code.arg("stride", "int")
        code.arg("ptr", self.pointer)
        code.arg("thread_id", "int")
        code.raw(f"""
        auto thread_offset = ThreadMap::initial_offset(thread_id);
        """)
        if self.k_contig:
            code.raw(f"""
            pointer_ = ptr + thread_offset[0] * {self.ld} + thread_offset[1];
            """)
        else:
            code.raw(f"""
            pointer_ = ptr + thread_offset[1] * {self.ld} + thread_offset[0];
            """)
        code.ctor_init("k_offset_", "0")
        return code

    @pccm.cuda.member_function(device=True, forceinline=True)
    def store(self):
        code = pccm.code()
        code.arg("frag", f"{self.fragment_t} const&")
        code.raw(f"""
        auto frag_ptr = reinterpret_cast<{self.const_access_pointer}>(&frag);
        TV_PRAGMA_UNROLL
        for (int s = 0; s < {self.iterations[0]}; ++s){{
            TV_PRAGMA_UNROLL
            for (int c = 0; c < {self.iterations[1]}; ++c){{
                int idx = s * {self.iterations[1]} + c;
        """)
        if self.k_contig:
            code.raw(f"""
                *reinterpret_cast<{self.access_pointer}>(
                    pointer_ + (s * {self.delta[0]}) * {self.ld} + c * {self.delta[1]} + k_offset_) = frag_ptr[idx];
            """)
        else:
            code.raw(f"""
                auto elems = reinterpret_cast<const {self.dtype}*>(frag_ptr + idx);
                TV_PRAGMA_UNROLL
                for (int v = 0; v < {self.vec}; ++v){{
                    pointer_[(c * {self.delta[1]} + v) * {self.ld} + s * {self.delta[0]} + k_offset_] = elems[v];
                }}
            """)
        code.raw(f"""
            }}
        }}
        """)
        return code

    @pccm.cuda.member_function(device=True, forceinline=True)
    def tile_increment(self):
        code = pccm.code()
        code.arg("num_tile", "int")
        code.raw(f"k_offset_ += num_tile * {self.tile_k};")
        return code

    @pccm.cuda.member_function(name="operator++",
                               device=True,
                               forceinline=True)
    def operator_pp(self):
        code = pccm.code()
        code.raw(f"""
        k_offset_ += {self.tile_k};
        return *this;
        """)
        return code.ret(f"{self.class_name}&")


class AmdWarpIterator(bases.GemmWarpIterator):
    """loads the operand fragments of one wavefront from a [rows][K] shared
    tile: for each 16-row block of the warp tile, lane l reads row l % 16 at
    K offset kpack * (l / 16) .. + kpack - 1 of the current inst_k slice,
    which is the MFMA operand register layout (lanes beyond
    16 * inst_k / kpack repeat the first ones); WMMA below.
    """
    def __init__(self, dtype: dtypes.DType, warp_rows: int, tile_k: int,
                 num_stage: int, inst_k: int, kpack: int,
                 rdna_layouts: bool = False, k32_step: bool = False):
        self.warp_rows = warp_rows
        self.inst_k = inst_k
        self.kpack = kpack
        # WMMA: gfx11 lanes hold all 16 K values of their row (lanes
        # 16-31 repeat lanes 0-15), gfx12 and gfx1250 lanes hold 8, loaded
        # as K = 8 * (l / 16) .. + 7 in A and B alike (see wmma/amd.py).
        # With k32_step, a gfx1250 step covers 32 K: lanes also hold
        # K = 16 + 8 * (l / 16) .. + 7. The fragment has room for 16 per
        # block; gfx12, and gfx1250 without k32_step, use the first 8.
        self.rdna_layouts = rdna_layouts
        self.k32_step = k32_step
        if rdna_layouts:
            assert kpack == 16 and inst_k == 16 and dtype.itemsize() == 2
        self.num_blocks = warp_rows // 16
        assert warp_rows % 16 == 0 and tile_k % inst_k == 0
        element_count = self.num_blocks * kpack
        super().__init__(dtype, element_count, kpack, dtype.itemsize() * kpack)
        self.add_dependency(TensorViewNVRTC, GemmBasicKernel)
        self.ld = amd_smem_ld(tile_k, num_stage, dtype)
        self.add_member("pointer_", self.const_pointer)
        self.add_member("k_index_", "int")

    @pccm.cuda.constructor(device=True, forceinline=True)
    def ctor(self):
        code = pccm.code()
        code.arg("ptr", self.pointer)
        code.arg("warp_idx_k,warp_idx_residual,lane_idx", "int")
        if self.rdna_layouts:
            code.raw(f"""
            #if {WMMA_GFX12_GUARD}
            int k_offset = ((lane_idx % 32) / 16) * 8;
            #else
            int k_offset = 0;
            #endif
            pointer_ = ptr + (warp_idx_residual * {self.warp_rows} + lane_idx % 16) * {self.ld} +
                k_offset;
            """)
        else:
            k_lanes = 16 * self.inst_k // self.kpack
            code.raw(f"""
            int lane = lane_idx % {k_lanes};
            pointer_ = ptr + (warp_idx_residual * {self.warp_rows} + lane % 16) * {self.ld} +
                (lane / 16) * {self.kpack};
            """)
        code.ctor_init("k_index_", "0")
        return code

    @pccm.cuda.member_function(device=True, forceinline=True)
    def load(self):
        code = pccm.code()
        code.arg("frag", f"{self.fragment_t}&")
        if self.rdna_layouts:
            # 16-byte pieces: two per block on gfx11 and in a gfx1250 32-K
            # step, one on gfx12
            code.raw(f"""
            auto frag_ptr = reinterpret_cast<int4*>(&frag);
            """)
            if self.k32_step:
                code.raw(f"""
                #if {WMMA_K32_GUARD}
                TV_PRAGMA_UNROLL
                for (int i = 0; i < {self.num_blocks}; ++i){{
                    TV_PRAGMA_UNROLL
                    for (int p = 0; p < 2; ++p){{
                        frag_ptr[i * 2 + p] = *reinterpret_cast<const int4*>(
                            pointer_ + i * {16 * self.ld} + k_index_ * 32 + p * 16);
                    }}
                }}
                #else
                """)
            code.raw(f"""
            #if {WMMA_GFX12_GUARD}
            constexpr int kPieces = 1;
            #else
            constexpr int kPieces = 2;
            #endif
            TV_PRAGMA_UNROLL
            for (int i = 0; i < {self.num_blocks}; ++i){{
                TV_PRAGMA_UNROLL
                for (int p = 0; p < kPieces; ++p){{
                    frag_ptr[i * 2 + p] = reinterpret_cast<const int4*>(
                        pointer_ + i * {16 * self.ld} + k_index_ * {self.inst_k})[p];
                }}
            }}
            """)
            if self.k32_step:
                code.raw("#endif")
            return code
        code.raw(f"""
        auto frag_ptr = reinterpret_cast<{self.access_pointer}>(&frag);
        TV_PRAGMA_UNROLL
        for (int i = 0; i < {self.num_blocks}; ++i){{
            frag_ptr[i] = *reinterpret_cast<{self.const_access_pointer}>(
                pointer_ + i * {16 * self.ld} + k_index_ * {self.inst_k});
        }}
        """)
        return code

    @pccm.cuda.member_function(device=True, forceinline=True)
    def set_kgroup_index(self):
        code = pccm.code()
        code.arg("wmma_k", "int")
        return code

    @pccm.cuda.member_function(device=True, forceinline=True)
    def tile_increment(self):
        code = pccm.code()
        code.arg("num", "int")
        code.raw(f"k_index_ += num;")
        return code

    @pccm.cuda.member_function(name="operator++",
                               device=True,
                               forceinline=True)
    def operator_pp(self):
        code = pccm.code()
        code.raw(f"""
        ++k_index_;
        return *this;
        """)
        return code.ret(f"{self.class_name}&")


class AmdOutWarpIterator(bases.GemmOutWarpIterator):
    """writes one output iteration of accumulators (row block i of every
    16x16 block of the warp tile) to the shared staging tile, which holds 16
    rows per warp along M.

    A lane holds rows row_base + e * kRowStep, e < rows_per_lane, of each
    16x16 block: row_base_expr is C++ that defines int row_base from lane,
    row_step C++ that defines constexpr int kRowStep (both may depend on the
    device target).
    """
    def __init__(self, dtype: dtypes.DType, warp_tile_shape: MetaArray[int],
                 stride: int, rows_per_lane: int, row_base_expr: str,
                 row_step: str):
        self.warp_tile_shape = warp_tile_shape
        self.num_n_blocks = warp_tile_shape[1] // 16
        self.rows_per_lane = rows_per_lane
        self.row_base_expr = row_base_expr
        self.row_step = row_step
        element_count = self.num_n_blocks * rows_per_lane
        super().__init__(dtype, element_count, 1, dtype.itemsize())
        self.add_dependency(TensorViewNVRTC, GemmBasicKernel)
        self.stride = stride
        self.add_member("pointer_", self.pointer)

    @pccm.cuda.constructor(device=True, forceinline=True)
    def ctor(self):
        code = pccm.code()
        code.arg("ptr", self.pointer)
        code.arg("warp_offset_m,warp_offset_n,lane_idx", "int")
        code.raw(f"""
        int lane = lane_idx;
        {self.row_base_expr}
        int row = warp_offset_m * 16 + row_base;
        pointer_ = ptr + row * {self.stride} + warp_offset_n * {self.warp_tile_shape[1]} + lane % 16;
        """)
        return code

    @pccm.cuda.member_function(device=True, forceinline=True)
    def store(self):
        code = pccm.code()
        code.arg("frag", f"{self.fragment_t} const&")
        code.raw(f"""
        {self.row_step}
        TV_PRAGMA_UNROLL
        for (int j = 0; j < {self.num_n_blocks}; ++j){{
            TV_PRAGMA_UNROLL
            for (int e = 0; e < {self.rows_per_lane}; ++e){{
                pointer_[e * kRowStep * {self.stride} + j * 16] = frag[j * {self.rows_per_lane} + e];
            }}
        }}
        """)
        return code

    @pccm.cuda.member_function(device=True, forceinline=True)
    def add_pointer_offset(self):
        code = pccm.code()
        code.arg("pointer_offset", "int")
        code.raw(f"pointer_ += pointer_offset;")
        return code
