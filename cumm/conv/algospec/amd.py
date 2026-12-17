# SPDX-License-Identifier: Apache-2.0
"""Implicit GEMM convolution on AMD matrix instructions: the convolution
input iterators of the tensor-op families with the AMD warp-level and
epilogue components."""

from typing import Optional

from cumm import dtypes
from cumm.conv.bases import ConvIterAlgo, ConvOpType
from cumm.conv.params import ConvProblem
from cumm.gemm.algospec.amd import (_FAMILY_INFO, MmaAmd, OutputAmd,
                                    _check_family, _check_input_coverage)
from cumm.gemm.algospec.core import GemmAlgo, ShuffleStrideType, TensorOp
from cumm.gemm.core import MetaArray

from .turing import InputTuring


class AlgoSpecificAmd(object):
    def __init__(self,
                 problem: ConvProblem,
                 tile_shape: MetaArray[int],
                 warp_tile_shape: MetaArray[int],
                 num_stage: int,
                 dtype_a: dtypes.DType,
                 dtype_b: dtypes.DType,
                 dtype_c: dtypes.DType,
                 dtype_acc: dtypes.DType,
                 dtype_comp: dtypes.DType,
                 iter_algo: ConvIterAlgo,
                 tensorop: Optional[TensorOp] = None,
                 algo: GemmAlgo = GemmAlgo.AmdMfma,
                 mask_sparse: bool = False,
                 increment_k_first: bool = False,
                 access_per_vector: int = 1,
                 int8_inference: bool = False):
        _check_family(algo, tile_shape, warp_tile_shape, dtype_a, dtype_b)
        trans_a, trans_b, _ = problem.get_gemm_trans_abc()
        self.warp_size = _FAMILY_INFO[algo][1]
        self.input_spec = InputTuring(problem, iter_algo, tile_shape,
                                      warp_tile_shape, dtype_a, dtype_b, algo,
                                      mask_sparse, increment_k_first,
                                      access_per_vector,
                                      warp_size=self.warp_size)
        _check_input_coverage(self.input_spec)
        self.mma_spec = MmaAmd(self.input_spec, tile_shape, warp_tile_shape,
                               num_stage, dtype_a, dtype_b, dtype_acc,
                               trans_a, trans_b, algo)
        shuffle_stride = ShuffleStrideType.NoShuffle
        if mask_sparse and not problem.op_type == ConvOpType.kBackwardWeight:
            shuffle_stride = ShuffleStrideType.ShuffleAC
        self.output_spec = OutputAmd(self.mma_spec,
                                     tile_shape,
                                     warp_tile_shape,
                                     dtype_c,
                                     dtype_acc,
                                     dtype_comp,
                                     algo,
                                     shuffle_stride=shuffle_stride,
                                     access_per_vector=access_per_vector,
                                     int8_inference=int8_inference,
                                     with_source=int8_inference)
        self.device_guard = self.mma_spec.warp_mma.arch_guard
