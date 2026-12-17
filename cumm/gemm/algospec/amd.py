# SPDX-License-Identifier: Apache-2.0
"""GEMM kernels on AMD matrix instructions (MFMA on CDNA, WMMA on RDNA).

A warp is one wavefront. Each warp computes its warp tile as 16x16 blocks;
the block-level pipeline, the global memory iterators and the epilogue
(shared staging tile, output iterator, output operators) are the ones the
other families use.
"""

from typing import Optional

from cumm import dtypes
from cumm.constants import CUMM_HIP_BUILD
from cumm.gemm import (constants, gemmmath, mask_iters, out_iters, output_op,
                       thread_map)
from cumm.gemm.algospec import bases
from cumm.gemm.amd_iters import (AmdOutWarpIterator, AmdSmemIterator,
                                 AmdWarpIterator, amd_smem_ld)
from cumm.gemm.bases import (GemmApply, GemmInputIterator,
                             GemmOutFragIterator, GemmOutputIterator,
                             GemmOutputOp, GemmOutSmemLoader,
                             GemmOutWarpIterator)
from cumm.gemm.core import MetaArray, seq
from cumm.gemm.wmma.amd import WMMA_GFX12_GUARD, WarpMmaAmd, WarpWmmaAmd

from .core import GemmAlgo, ShuffleStrideType, TensorOp

_RDNA_ROW_BASE = f"""
#if {WMMA_GFX12_GUARD}
int row_base = 8 * ((lane % 32) / 16);
#else
int row_base = (lane % 32) / 16;
#endif
"""
_RDNA_ROW_STEP = f"""
#if {WMMA_GFX12_GUARD}
constexpr int kRowStep = 1;
#else
constexpr int kRowStep = 2;
#endif
"""

_FAMILY_INFO = {
    # algo: (family, warp size, rows a lane holds per 16x16 D block,
    #        C++ defining the lane's first D row, C++ defining the row step)
    GemmAlgo.AmdMfma: ("mfma", 64, 4, "int row_base = 4 * (lane / 16);",
                       "constexpr int kRowStep = 1;"),
    # gfx11 holds D rows 2e + l / 16, gfx12 and gfx1250 rows 8 * (l / 16) + e
    GemmAlgo.AmdWmma: ("wmma", 32, 8, _RDNA_ROW_BASE, _RDNA_ROW_STEP),
}


def _check_family(algo: GemmAlgo, tile_shape, warp_tile_shape,
                  dtype_a: dtypes.DType, dtype_b: dtypes.DType):
    if not CUMM_HIP_BUILD:
        raise NotImplementedError(f"{algo.value} kernels need a HIP build")
    assert dtype_a == dtype_b and dtype_a in (dtypes.float16,
                                              dtypes.bfloat16)
    assert warp_tile_shape[2] == tile_shape[2], "split k inside a block isn't supported"
    assert warp_tile_shape[0] % 16 == 0 and warp_tile_shape[1] % 16 == 0
    # the block pipeline loads the next tile in the first warp K step and
    # stores it in the last, and double buffers warp fragments by step
    # parity: it needs an even number of 16-K steps, at least two.
    assert tile_shape[2] % 32 == 0, "tile K must be a multiple of 32"


def _check_input_coverage(input_spec: bases.Input):
    # the global load thread maps must give every thread one place and load
    # the whole tile: a raked warp whose contiguous extent does not divide
    # the warp leaves part of the tile unloaded.
    for name, tmap in (("A", input_spec.tmap_a), ("B", input_spec.tmap_b)):
        covered = tmap.warp_count * tmap.iterations * tmap.warp_shape
        assert (covered == tmap.tile_access_shape and
                tmap.warp_count.prod() * tmap.warp_size == tmap.num_threads), (
                    f"the {name} load thread map does not cover the tile "
                    f"{list(tmap.tile_shape)}")


class InputAmd(bases.Input):
    def __init__(self,
                 tile_shape: MetaArray[int],
                 warp_tile_shape: MetaArray[int],
                 dtype_a: dtypes.DType,
                 dtype_b: dtypes.DType,
                 trans_a: bool,
                 trans_b: bool,
                 algo: GemmAlgo,
                 shuffle_stride: ShuffleStrideType = ShuffleStrideType.NoShuffle):
        _, warp_size, _, _, _ = _FAMILY_INFO[algo]
        m, n, k = tile_shape[0], tile_shape[1], tile_shape[2]
        self._trans_a = trans_a
        self._trans_b = trans_b
        self._tile_shape = tile_shape
        self.input_tile_shape_a = seq(k, m) if trans_a else seq(m, k)
        self.input_tile_shape_b = seq(n, k) if trans_b else seq(k, n)
        self.advance_axis_a = 0 if trans_a else 1
        self.advance_axis_b = 1 if trans_b else 0
        self.warp_count_shape = tile_shape // warp_tile_shape
        self.warp_count = self.warp_count_shape.prod()
        self.num_threads = self.warp_count * warp_size
        access_size_bits = 128
        self.alignment_a = access_size_bits // dtype_a.bitsize()
        self.alignment_b = access_size_bits // dtype_b.bitsize()
        self.input_sub_tile_shape_a = seq(1, self.alignment_a)
        self.input_sub_tile_shape_b = seq(1, self.alignment_b)
        # threads are raked in groups of 32 along the contiguous dim
        self.tmap_a = thread_map.PitchLinearWarpRaked(
            self.input_tile_shape_a, self.input_sub_tile_shape_a,
            self._raked_shape(self.input_tile_shape_a, self.alignment_a),
            self.num_threads)
        self.tmap_b = thread_map.PitchLinearWarpRaked(
            self.input_tile_shape_b, self.input_sub_tile_shape_b,
            self._raked_shape(self.input_tile_shape_b, self.alignment_b),
            self.num_threads)
        shuffle_a = shuffle_stride != ShuffleStrideType.NoShuffle
        shuffle_b = shuffle_stride == ShuffleStrideType.ShuffleAB
        inp_iter_a_param = mask_iters.MaskTileIteratorParams(
            dtype_a, self.input_tile_shape_a, self.input_sub_tile_shape_a,
            self.tmap_a, self.advance_axis_a, shuffle_a)
        inp_iter_b_param = mask_iters.MaskTileIteratorParams(
            dtype_b, self.input_tile_shape_b, self.input_sub_tile_shape_b,
            self.tmap_b, self.advance_axis_b, shuffle_b)
        self.inp_iter_a = mask_iters.MaskTileIterator(
            dtype_a, self.input_tile_shape_a, self.input_sub_tile_shape_a,
            self.tmap_a, inp_iter_a_param, self.advance_axis_a,
            self.alignment_a, False, True, shuffle_a)
        self.inp_iter_b = mask_iters.MaskTileIterator(
            dtype_b, self.input_tile_shape_b, self.input_sub_tile_shape_b,
            self.tmap_b, inp_iter_b_param, self.advance_axis_b,
            self.alignment_b, False, True, shuffle_b)

    @staticmethod
    def _raked_shape(input_tile_shape: MetaArray[int], vec: int):
        contig_threads = min(input_tile_shape[1] // vec, constants.WARP_SIZE)
        return seq(constants.WARP_SIZE // contig_threads, contig_threads)

    @property
    def input_iter_a(self) -> GemmInputIterator:
        return self.inp_iter_a

    @property
    def input_iter_b(self) -> GemmInputIterator:
        return self.inp_iter_b

    @property
    def trans_a(self) -> bool:
        return self._trans_a

    @property
    def trans_b(self) -> bool:
        return self._trans_b

    @property
    def tile_shape(self) -> MetaArray[int]:
        return self._tile_shape


class MmaAmd(bases.Mma):
    def __init__(self, input_spec: InputAmd, tile_shape: MetaArray[int],
                 warp_tile_shape: MetaArray[int], num_stage: int,
                 dtype_a: dtypes.DType, dtype_b: dtypes.DType,
                 dtype_acc: dtypes.DType, trans_a: bool, trans_b: bool,
                 algo: GemmAlgo):
        family, warp_size, _, _, _ = _FAMILY_INFO[algo]
        self._input_spec = input_spec
        self.warp_size = warp_size
        self.warp_count_shape = tile_shape // warp_tile_shape
        self.warp_count = self.warp_count_shape.prod()
        self.num_threads = self.warp_count * warp_size
        self._partk = self.warp_count_shape[2]
        tile_k = tile_shape[2]
        if family == "wmma":
            self._warp_mma = WarpWmmaAmd(warp_tile_shape, dtype_a, dtype_acc,
                                         tile_k)
        else:
            self._warp_mma = WarpMmaAmd(family, warp_tile_shape, dtype_a,
                                        dtype_acc, tile_k)
        self._smem_iter_a = AmdSmemIterator(dtype_a, input_spec.tmap_a,
                                            input_spec.input_tile_shape_a,
                                            input_spec.input_sub_tile_shape_a,
                                            not trans_a, tile_shape[0], tile_k,
                                            num_stage)
        self._smem_iter_b = AmdSmemIterator(dtype_b, input_spec.tmap_b,
                                            input_spec.input_tile_shape_b,
                                            input_spec.input_sub_tile_shape_b,
                                            trans_b, tile_shape[1], tile_k,
                                            num_stage)
        wm = self._warp_mma
        rdna = family == "wmma"
        self._warp_iter_a = AmdWarpIterator(dtype_a, warp_tile_shape[0],
                                            tile_k, num_stage, wm.inst_k,
                                            wm.kpack, rdna, wm.k32_step)
        self._warp_iter_b = AmdWarpIterator(dtype_b, warp_tile_shape[1],
                                            tile_k, num_stage, wm.inst_k,
                                            wm.kpack, rdna, wm.k32_step)
        # the shared memory storage is sized as (K * stages) x (rows + pad);
        # choose pad so it holds rows x (K * stages + K padding).
        k_total = tile_k * num_stage

        def rows_pad(rows: int, dtype: dtypes.DType):
            extra = rows * (amd_smem_ld(tile_k, num_stage, dtype) - k_total)
            return (extra + k_total - 1) // k_total

        self._padding_mn = seq(rows_pad(tile_shape[0], dtype_a),
                               rows_pad(tile_shape[1], dtype_b))
        if rdna:
            # C++: the step count differs between the device passes
            self._num_warp_mma_iters = "WarpMma::k_steps()"
        else:
            self._num_warp_mma_iters = tile_k // wm.inst_k
        self._accumulator_size = (wm.blocks_m * wm.blocks_n *
                                  wm.acc_per_block)

    @property
    def input_spec(self) -> bases.Input:
        return self._input_spec

    @property
    def padding_mn(self):
        return self._padding_mn

    @property
    def partk(self):
        return self._partk

    @property
    def smem_iter_a(self):
        return self._smem_iter_a

    @property
    def smem_iter_b(self):
        return self._smem_iter_b

    @property
    def warp_iter_a(self):
        return self._warp_iter_a

    @property
    def warp_iter_b(self):
        return self._warp_iter_b

    @property
    def warp_mma(self):
        return self._warp_mma

    @property
    def num_warp_mma_iters(self):
        return self._num_warp_mma_iters

    @property
    def accumulator_size(self) -> int:
        return self._accumulator_size


class OutputAmd(bases.Output):
    """each output iteration writes one 16-row block of every warp tile:
    tile rows warp_m * WM + iter * 16 + [0, 16).
    """
    def __init__(self,
                 mma_spec: MmaAmd,
                 tile_shape: MetaArray[int],
                 warp_tile_shape: MetaArray[int],
                 dtype_c: dtypes.DType,
                 dtype_acc: dtypes.DType,
                 dtype_comp: dtypes.DType,
                 algo: GemmAlgo,
                 shuffle_stride: ShuffleStrideType = ShuffleStrideType.NoShuffle,
                 access_per_vector: int = 1,
                 int8_inference: bool = False,
                 with_source: bool = False):
        _, _, rows_per_lane, row_base, row_step = _FAMILY_INFO[algo]
        self._mma_spec = mma_spec
        wm = mma_spec.warp_mma
        self.warp_count_shape = tile_shape // warp_tile_shape
        # the epilogue thread maps count threads in groups of 32
        logical_warp_count = mma_spec.num_threads // constants.WARP_SIZE
        self.acc_frag_iter = out_iters.OutFragIter(dtype_acc,
                                                   wm.acc_per_block,
                                                   wm.blocks_n)
        self.out_smem_padding = seq(0, 4)
        out_stride = tile_shape[1] + self.out_smem_padding[1]
        self.out_warp_tile_iter = AmdOutWarpIterator(dtype_acc,
                                                     warp_tile_shape,
                                                     out_stride,
                                                     rows_per_lane, row_base,
                                                     row_step)
        self.part_shape = seq(1, 1, self.warp_count_shape[0], 16,
                              tile_shape[1])
        self.part_dilation = seq(1, 1, 1, warp_tile_shape[0] // 16, 1)
        self.smem_part_dilation = seq(1, 1, 1, 1, 1)
        self._num_out_iters = warp_tile_shape[0] // 16
        self._frag_per_iter = 1
        output_op_count = 128 // dtype_c.bitsize()
        self.output_op_count = output_op_count
        self.out_tmap = thread_map.Out5DLinear(dtype_acc, self.part_shape,
                                               self.part_dilation,
                                               logical_warp_count,
                                               output_op_count)
        self.out_smem_tmap = thread_map.Out5DLinear(dtype_acc,
                                                    self.part_shape,
                                                    self.smem_part_dilation,
                                                    logical_warp_count,
                                                    output_op_count)
        self.shared_mem_alignment = dtype_acc.bitsize(
        ) * self.out_tmap.element_per_acc // 8
        self.out_smem_loader = out_iters.OutSmemLoader(
            dtype_acc, self.out_smem_tmap, output_op_count, out_stride,
            self.shared_mem_alignment)
        shuffle = shuffle_stride == ShuffleStrideType.ShuffleAC
        out_iter_params = out_iters.OutIteratorParams(self.out_tmap, shuffle)
        bias_out_iter_params = out_iters.OutIteratorParams(
            self.out_tmap, False, int8_inference)
        self._out_iter = out_iters.OutIterator(
            dtype_c,
            self.out_tmap,
            out_iter_params,
            self.part_shape,
            self.part_dilation,
            output_op_count,
            shuffle_in_stride=shuffle,
            access_per_vector=access_per_vector,
            with_source=with_source)
        self._const_out_iter = out_iters.OutIterator(
            dtype_c,
            self.out_tmap,
            out_iter_params,
            self.part_shape,
            self.part_dilation,
            output_op_count,
            read_only=True,
            shuffle_in_stride=shuffle,
            access_per_vector=access_per_vector)
        rate = min(max(dtype_comp.bitsize() // dtype_c.bitsize(), 1),
                   output_op_count)
        self.int8_scalebias_iterator = out_iters.OutIterator(
            dtype_comp,
            self.out_tmap,
            bias_out_iter_params,
            self.part_shape,
            self.part_dilation,
            output_op_count,
            read_only=True,
            shuffle_in_stride=False,
            access_per_vector=rate)
        out_unary_op = gemmmath.UnaryActivation(dtype_comp, dtype_c,
                                                output_op_count)
        if int8_inference:
            self._output_op = output_op.linear.Int8Inference(
                dtype_c, output_op_count, dtype_acc, dtype_comp, out_unary_op)
        else:
            self._output_op = output_op.linear.LinearCombination(
                dtype_c, output_op_count, dtype_acc, dtype_comp, out_unary_op)
        self._apply_op = output_op.apply.ApplyOutputOp(
            output_op_count, self.output_op, self.out_iter.fragment_t,
            self.out_smem_loader.fragment_t,
            self.int8_scalebias_iterator.fragment_t, int8_inference)

    @property
    def mma_spec(self) -> bases.Mma:
        return self._mma_spec

    @property
    def smem_padding(self) -> MetaArray[int]:
        return self.out_smem_padding

    @property
    def frag_iter(self) -> GemmOutFragIterator:
        return self.acc_frag_iter

    @property
    def warp_store_iter(self) -> GemmOutWarpIterator:
        return self.out_warp_tile_iter

    @property
    def smem_loader(self) -> GemmOutSmemLoader:
        return self.out_smem_loader

    @property
    def out_iter(self) -> GemmOutputIterator:
        return self._out_iter

    @property
    def const_out_iter(self) -> GemmOutputIterator:
        return self._const_out_iter

    @property
    def int8_scalebias_out_iter(self) -> GemmOutputIterator:
        return self.int8_scalebias_iterator

    @property
    def num_out_iters(self) -> int:
        return self._num_out_iters

    @property
    def frag_per_iter(self) -> int:
        return self._frag_per_iter

    @property
    def output_op(self) -> GemmOutputOp:
        return self._output_op

    @property
    def apply_op(self) -> GemmApply:
        return self._apply_op


class AlgoSpecificAmd(object):
    def __init__(
            self,
            tile_shape: MetaArray[int],
            warp_tile_shape: MetaArray[int],
            num_stage: int,
            dtype_a: dtypes.DType,
            dtype_b: dtypes.DType,
            dtype_c: dtypes.DType,
            dtype_acc: dtypes.DType,
            dtype_comp: dtypes.DType,
            trans_a: bool,
            trans_b: bool,
            trans_c: bool,
            tensorop: Optional[TensorOp] = None,
            algo: GemmAlgo = GemmAlgo.AmdMfma,
            shuffle_stride: ShuffleStrideType = ShuffleStrideType.NoShuffle):
        _check_family(algo, tile_shape, warp_tile_shape, dtype_a, dtype_b)
        self.warp_size = _FAMILY_INFO[algo][1]
        self.input_spec = InputAmd(tile_shape, warp_tile_shape, dtype_a,
                                   dtype_b, trans_a, trans_b, algo,
                                   shuffle_stride)
        _check_input_coverage(self.input_spec)
        self.mma_spec = MmaAmd(self.input_spec, tile_shape, warp_tile_shape,
                               num_stage, dtype_a, dtype_b, dtype_acc,
                               trans_a, trans_b, algo)
        self.output_spec = OutputAmd(self.mma_spec, tile_shape,
                                     warp_tile_shape, dtype_c, dtype_acc,
                                     dtype_comp, algo, shuffle_stride)
        self.device_guard = self.mma_spec.warp_mma.arch_guard
