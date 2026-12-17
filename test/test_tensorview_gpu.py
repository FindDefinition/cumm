# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the tensorview device layer: warp-aggregated atomics with
partly active warps, the 32-lane warp operations, block reduce, the
linear hash table and the saturating float to int8 conversion.

Set CUMM_TEST_BUILD_DIR to keep the built module between runs.
"""

import os
from pathlib import Path

import numpy as np
import pccm
import pytest

from cumm.constants import CUMM_CPU_ONLY_BUILD

pytestmark = pytest.mark.skipif(CUMM_CPU_ONLY_BUILD,
                                reason="needs a GPU build of cumm")

_BUILD_ROOT = Path(
    os.getenv("CUMM_TEST_BUILD_DIR",
              str(Path(__file__).parent / "build" / "test_tensorview_gpu")))

_KERNELS = r"""
namespace tvtest {
namespace {

template <typename T>
__global__ void agg_inc_kernel(T *out, T *counter, int n, int mod,
                               bool parallel_ops) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) {
    return;
  }
  if (tid % mod != 0) {
    out[tid] = parallel_ops ? tv::parallel::atomicAggInc(counter)
                            : tv::cuda::atomicAggInc(counter);
  } else {
    out[tid] = T(-1);
  }
}

__global__ void warp_ops_kernel(int *out, int n) {
  namespace op = tv::parallel;
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = op::lane_index();
  int v[10];
  v[0] = lane;
  v[1] = op::warp_index();
  v[2] = int(op::warp_ballot(lane % 3 == 0));
  v[3] = op::warp_sum(lane);
  v[4] = op::shfl(lane, 5);
  v[5] = op::shfl_xor(lane, 1);
  v[6] = op::shfl_down(lane, 1);
  v[7] = int(op::warp_all(lane < 40)) + 2 * int(op::warp_all(lane < 16));
  v[8] = int(op::warp_any(lane == 31)) + 2 * int(op::warp_any(lane > 40));
  v[9] = int(op::detail::lanemask_lt());
  if (tid < n) {
    for (int i = 0; i < 10; ++i) {
      out[tid * 10 + i] = v[i];
    }
  }
}

__global__ void block_reduce_kernel(float *out, const float *in) {
  __shared__ float smem[256 / 32];
  float val = in[blockIdx.x * 256 + threadIdx.x];
  float res = tv::parallel::block_reduce_sum_full<256, float>(val, smem);
  if (threadIdx.x == 0) {
    out[blockIdx.x] = res;
  }
}

__global__ void to_int8_kernel(int8_t *out, const float *in, int n) {
  using namespace tv::gemm;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  // the int8 specializations exist only in the device pass
#if defined(TV_DEVICE_COMPILE)
  float v = in[i];
  tv::half_t h(v);
  out[i * 4] = NumericConverter<int8_t, float, FloatRoundStyle::round_to_nearest>::convert(v);
  out[i * 4 + 1] = NumericConverter<int8_t, float, FloatRoundStyle::round_toward_zero>::convert(v);
  out[i * 4 + 2] = NumericConverter<int8_t, tv::half_t, FloatRoundStyle::round_to_nearest>::convert(h);
  out[i * 4 + 3] = NumericConverter<int8_t, tv::half_t, FloatRoundStyle::round_toward_zero>::convert(h);
#endif
}

} // namespace
} // namespace tvtest
"""


class _KernelIncludes(pccm.Class):
    def __init__(self):
        super().__init__()
        from cumm.common import TensorViewHashKernel
        self.add_dependency(TensorViewHashKernel)
        self.add_include("tensorview/parallel/all.h")
        self.add_include("tensorview/cuda/launch.h")
        self.add_include("tensorview/gemm/math/numeric_convert.h")


class TvGpuTest(pccm.Class):
    def __init__(self):
        super().__init__()
        from cumm.common import TensorView
        self.add_dependency(TensorView)

    @pccm.pybind.mark
    @pccm.cuda.static_function
    def agg_inc(self):
        code = pccm.code()
        code.add_dependency(_KernelIncludes)
        code.code_after_include = _KERNELS
        code.arg("out, counter", "tv::Tensor")
        code.arg("mod", "int")
        code.arg("parallel_ops", "bool")
        code.raw(f"""
        int n = out.dim(0);
        tv::cuda::Launch launcher(n);
        if (out.dtype() == tv::int32) {{
            launcher(tvtest::agg_inc_kernel<int32_t>, out.data_ptr<int32_t>(),
                     counter.data_ptr<int32_t>(), n, mod, parallel_ops);
        }} else {{
            TV_ASSERT_INVALID_ARG(out.dtype() == tv::uint64, "error");
            launcher(tvtest::agg_inc_kernel<unsigned long long>,
                     reinterpret_cast<unsigned long long*>(out.data_ptr<uint64_t>()),
                     reinterpret_cast<unsigned long long*>(counter.data_ptr<uint64_t>()),
                     n, mod, parallel_ops);
        }}
        TV_CHECK_CUDA_ERR_V2("agg_inc");
        """)
        return code

    @pccm.pybind.mark
    @pccm.cuda.static_function
    def warp_ops(self):
        code = pccm.code()
        code.add_dependency(_KernelIncludes)
        code.code_after_include = _KERNELS
        code.arg("out", "tv::Tensor")
        code.arg("block_size", "int")
        code.raw(f"""
        int n = out.dim(0);
        tv::cuda::Launch launcher(tv::div_up(n, block_size), block_size);
        launcher(tvtest::warp_ops_kernel, out.data_ptr<int>(), n);
        TV_CHECK_CUDA_ERR_V2("warp_ops");
        """)
        return code

    @pccm.pybind.mark
    @pccm.cuda.static_function
    def to_int8(self):
        code = pccm.code()
        code.add_dependency(_KernelIncludes)
        code.code_after_include = _KERNELS
        code.arg("out, inp", "tv::Tensor")
        code.raw(f"""
        int n = inp.dim(0);
        tv::cuda::Launch launcher(n);
        launcher(tvtest::to_int8_kernel, out.data_ptr<int8_t>(),
                 inp.data_ptr<const float>(), n);
        TV_CHECK_CUDA_ERR_V2("to_int8");
        """)
        return code

    @pccm.pybind.mark
    @pccm.cuda.static_function
    def block_reduce(self):
        code = pccm.code()
        code.add_dependency(_KernelIncludes)
        code.code_after_include = _KERNELS
        code.arg("out, inp", "tv::Tensor")
        code.raw(f"""
        tv::cuda::Launch launcher(out.dim(0), 256);
        launcher(tvtest::block_reduce_kernel, out.data_ptr<float>(),
                 inp.data_ptr<const float>());
        TV_CHECK_CUDA_ERR_V2("block_reduce");
        """)
        return code

    @pccm.pybind.mark
    @pccm.cuda.static_function
    def hash_insert_count(self):
        """insert keys, look them up, then count the table entries with
        iterate_table (which uses warp-aggregated atomics).
        """
        code = pccm.code()
        code.add_dependency(_KernelIncludes)
        code.arg("keys, values, table_storage, out_values, out_items, count",
                 "tv::Tensor")
        code.raw(f"""
        int n = keys.dim(0);
        tv::dispatch<int32_t, int64_t>(keys.dtype(), [&](auto IK){{
            using K = TV_DECLTYPE(IK);
            using table_t = tv::hash::LinearHashTable<K, int32_t>;
            using pair_t = typename table_t::value_type;
            int hash_size = table_storage.nbytes() / sizeof(pair_t);
            table_t table(reinterpret_cast<pair_t*>(table_storage.raw_data()),
                          hash_size);
            tv::cuda::Launch launcher_clear(hash_size);
            launcher_clear(tv::hash::clear_map_kernel<table_t>, table);
            tv::Tensor items = tv::empty({{n * int64_t(sizeof(pair_t))}},
                                         tv::uint8, 0);
            auto items_ptr = reinterpret_cast<pair_t*>(items.raw_data());
            tv::Tensor items_cpu = tv::empty({{n * int64_t(sizeof(pair_t))}},
                                             tv::uint8, -1);
            auto items_cpu_ptr = reinterpret_cast<pair_t*>(items_cpu.raw_data());
            auto keys_cpu = keys.cpu();
            auto values_cpu = values.cpu();
            for (int i = 0; i < n; ++i){{
                items_cpu_ptr[i].first = keys_cpu.data_ptr<K>()[i];
                items_cpu_ptr[i].second = values_cpu.data_ptr<int32_t>()[i];
            }}
            items.copy_(items_cpu);
            tv::cuda::Launch launcher(n);
            launcher(tv::hash::insert<table_t>, table, items_ptr, size_t(n));
            for (int i = 0; i < n; ++i){{
                items_cpu_ptr[i].second = -1;
            }}
            items.copy_(items_cpu);
            launcher(tv::hash::lookup<table_t>, table, items_ptr, size_t(n));
            items_cpu.copy_(items);
            auto out_values_cpu = tv::empty({{n}}, tv::int32, -1);
            for (int i = 0; i < n; ++i){{
                out_values_cpu.data_ptr<int32_t>()[i] = items_cpu_ptr[i].second;
            }}
            out_values.copy_(out_values_cpu);
            launcher_clear(tv::hash::iterate_table<table_t>, table,
                           reinterpret_cast<pair_t*>(out_items.raw_data()),
                           count.data_ptr<int32_t>(), -1,
                           int(out_items.nbytes() / sizeof(pair_t)));
        }});
        TV_CHECK_CUDA_ERR_V2("hash");
        """)
        return code


@pytest.fixture(scope="module")
def lib():
    from cumm.common import get_hip_build_kwargs
    cu = TvGpuTest()
    cu.namespace = "tvtest"
    build_dir = _BUILD_ROOT
    mod = pccm.builder.build_pybind([cu],
                                    build_dir / "tvtest",
                                    build_dir=build_dir / "build",
                                    pybind_file_suffix=".cc",
                                    verbose=False,
                                    disable_anno=True,
                                    std="c++17",
                                    **get_hip_build_kwargs())
    return mod.tvtest.TvGpuTest


@pytest.mark.parametrize("dtype", ["int32", "uint64"])
@pytest.mark.parametrize("parallel_ops", [False, True])
@pytest.mark.parametrize("mod", [1, 2, 3, 7, 64])
def test_atomic_agg_inc_partial_warps(lib, dtype, parallel_ops, mod):
    from cumm import tensorview as tv
    if mod == 1:
        mod = 1 << 30  # every thread active
    tvdtype = tv.int32 if dtype == "int32" else tv.uint64
    n = 10007
    out = tv.zeros([n], tvdtype, 0)
    counter = tv.zeros([1], tvdtype, 0)
    lib.agg_inc(out, counter, mod, parallel_ops)
    out_np = out.cpu().numpy().astype(np.int64)
    count = int(counter.cpu().numpy()[0])
    active = np.arange(n) % mod != 0
    assert count == active.sum()
    if dtype == "uint64":
        out_np[~active] = -1
    np.testing.assert_array_equal(np.sort(out_np[active]), np.arange(count))
    assert (out_np[~active] == -1).all()


@pytest.mark.parametrize("block_size", [64, 96, 256])
def test_warp_ops(lib, block_size):
    from cumm import tensorview as tv
    n = block_size * 3
    out = tv.zeros([n, 10], tv.int32, 0)
    lib.warp_ops(out, block_size)
    res = out.cpu().numpy().astype(np.int64)
    tid = np.arange(n)
    lane = (tid % block_size) % 32
    np.testing.assert_array_equal(res[:, 0], lane)
    np.testing.assert_array_equal(res[:, 1], (tid % block_size) // 32)
    ballot = sum(1 << i for i in range(32) if i % 3 == 0)
    np.testing.assert_array_equal(res[:, 2] & 0xffffffff, ballot)
    assert (res[lane == 0, 3] == sum(range(32))).all()
    np.testing.assert_array_equal(res[:, 4], 5)
    np.testing.assert_array_equal(res[:, 5], lane ^ 1)
    np.testing.assert_array_equal(res[:, 6], np.where(lane < 31, lane + 1, lane))
    np.testing.assert_array_equal(res[:, 7], 1)
    np.testing.assert_array_equal(res[:, 8], 1)
    np.testing.assert_array_equal(res[:, 9] & 0xffffffff, (1 << lane) - 1)


def test_block_reduce(lib):
    from cumm import tensorview as tv
    blocks = 13
    inp = np.random.default_rng(0).uniform(-1, 1, size=[blocks * 256]).astype(np.float32)
    inp_tv = tv.from_numpy(inp).cuda()
    out = tv.zeros([blocks], tv.float32, 0)
    lib.block_reduce(out, inp_tv)
    ref = inp.reshape(blocks, 256).astype(np.float64).sum(1)
    np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("key_dtype", [np.int32, np.int64])
def test_hash_table(lib, key_dtype):
    from cumm import tensorview as tv
    rng = np.random.default_rng(1)
    n = 50000
    keys = rng.choice(np.iinfo(np.int32).max - 1, size=n, replace=False).astype(key_dtype)
    if key_dtype == np.int64:
        keys = keys * 4096 + 7
    values = rng.integers(0, 1 << 30, size=n).astype(np.int32)
    keys_tv = tv.from_numpy(keys).cuda()
    values_tv = tv.from_numpy(values).cuda()
    pair_size = 2 * np.dtype(key_dtype).itemsize
    table = tv.empty([2 * n * pair_size], tv.uint8, 0)
    out_values = tv.zeros([n], tv.int32, 0)
    out_items = tv.empty([2 * n * pair_size], tv.uint8, 0)
    count = tv.zeros([1], tv.int32, 0)
    lib.hash_insert_count(keys_tv, values_tv, table, out_values, out_items,
                          count)
    np.testing.assert_array_equal(out_values.cpu().numpy(), values)
    assert int(count.cpu().numpy()[0]) == n


def test_float_to_int8(lib):
    """saturating conversion with CUDA's cvt.{rni,rzi}.sat.s8 results: NaN
    gives 0, out-of-range values clamp, ties round to even."""
    from cumm import tensorview as tv
    vals = np.array([
        np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0, 0.5, 1.5, 2.5, -0.5,
        -1.5, -2.5, 1.4, -1.6, 126.5, 127.4, 127.5, 128.0, 300.0, 1e10,
        -127.5, -128.4, -128.5, -129.0, -1e10
    ], np.float32)
    inp = tv.from_numpy(vals).cuda()
    out = tv.zeros([len(vals), 4], tv.int8, 0)
    lib.to_int8(out, inp)
    res = out.cpu().numpy()
    finite = np.nan_to_num(vals, nan=0.0, posinf=1e30, neginf=-1e30)
    half = vals.astype(np.float16).astype(np.float32)
    half = np.nan_to_num(half, nan=0.0, posinf=1e30, neginf=-1e30)
    expected = np.stack([
        np.clip(np.rint(finite), -128, 127),
        np.clip(np.trunc(finite), -128, 127),
        np.clip(np.rint(half), -128, 127),
        np.clip(np.trunc(half), -128, 127),
    ], axis=1).astype(np.int8)
    np.testing.assert_array_equal(res, expected)


_HD_INT8_KERNELS = r"""
namespace tvtest {
namespace {

// called from host and device code, as an int8 epilogue with an f16
// compute type is
TV_HOST_DEVICE_INLINE void half_to_int8(int8_t *out, float v) {
  using namespace tv::gemm;
  tv::half_t h(v);
  out[0] = NumericConverter<int8_t, tv::half_t, FloatRoundStyle::round_to_nearest>::convert(h);
  out[1] = NumericConverter<int8_t, tv::half_t, FloatRoundStyle::round_toward_zero>::convert(h);
}

__global__ void half_to_int8_kernel(int8_t *out, const float *in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    half_to_int8(out + i * 2, in[i]);
  }
}

} // namespace
} // namespace tvtest
"""


class TvInt8HostDeviceTest(pccm.Class):
    def __init__(self):
        super().__init__()
        from cumm.common import TensorView
        self.add_dependency(TensorView)

    @pccm.pybind.mark
    @pccm.cuda.static_function
    def half_to_int8(self):
        code = pccm.code()
        code.add_dependency(_KernelIncludes)
        code.code_after_include = _HD_INT8_KERNELS
        code.arg("out_dev, out_host, inp", "tv::Tensor")
        code.raw(f"""
        int n = inp.dim(0);
        tv::cuda::Launch launcher(n);
        launcher(tvtest::half_to_int8_kernel, out_dev.data_ptr<int8_t>(),
                 inp.data_ptr<const float>(), n);
        TV_CHECK_CUDA_ERR_V2("half_to_int8");
        auto inp_cpu = inp.cpu();
        for (int i = 0; i < n; ++i) {{
            tvtest::half_to_int8(out_host.data_ptr<int8_t>() + i * 2,
                                 inp_cpu.data_ptr<const float>()[i]);
        }}
        """)
        return code


def test_half_to_int8_host_and_device():
    """int8 from f16 through a host and device function, in both passes:
    round to nearest even or toward zero, saturating, NaN gives 0 (CUDA's
    cvt.{rni,rzi}.sat.s8.f32 of the value as float)."""
    from cumm import tensorview as tv
    from cumm.common import get_hip_build_kwargs
    cu = TvInt8HostDeviceTest()
    cu.namespace = "tvtest_hd"
    mod = pccm.builder.build_pybind([cu],
                                    _BUILD_ROOT / "tvtest_hd",
                                    build_dir=_BUILD_ROOT / "build_hd",
                                    pybind_file_suffix=".cc",
                                    verbose=False,
                                    disable_anno=True,
                                    std="c++17",
                                    **get_hip_build_kwargs())
    lib = mod.tvtest_hd.TvInt8HostDeviceTest
    vals = np.array([
        np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0, 0.5, 1.5, 2.5, 3.5,
        -0.5, -1.5, -2.5, 1.4, -1.6, 0.25, -0.75, 126.5, 127.0, 127.25,
        127.5, 128.0, 300.0, 65504.0, -127.5, -128.0, -128.5, -129.0,
        -300.0, -65504.0, 6e-8, -6e-8
    ], np.float32)
    inp = tv.from_numpy(vals).cuda()
    out_dev = tv.zeros([len(vals), 2], tv.int8, 0)
    out_host = tv.zeros([len(vals), 2], tv.int8, -1)
    lib.half_to_int8(out_dev, out_host, inp)
    half = vals.astype(np.float16).astype(np.float32)
    half = np.nan_to_num(half, nan=0.0, posinf=1e30, neginf=-1e30)
    expected = np.stack([
        np.clip(np.rint(half), -128, 127),
        np.clip(np.trunc(half), -128, 127),
    ], axis=1).astype(np.int8)
    np.testing.assert_array_equal(out_dev.cpu().numpy(), expected)
    np.testing.assert_array_equal(out_host.numpy(), expected)
