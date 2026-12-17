# SPDX-License-Identifier: Apache-2.0
"""helpers shared by the GPU tests: bfloat16 data as bit patterns (numpy has
no bfloat16) and rounding tolerances."""

import numpy as np


def bf16_round(x: np.ndarray) -> np.ndarray:
    """round float32 values to the nearest bfloat16 (ties to even)."""
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7fff + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def to_tv(x: np.ndarray, dtype):
    """device tensor of dtype from a numpy array (bfloat16 from float32
    values already representable in bfloat16)."""
    from cumm import dtypes
    from cumm import tensorview as tv
    if dtype == dtypes.bfloat16:
        bits = (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        return tv.from_numpy(bits).type_view(tv.bfloat16).cuda()
    return tv.from_numpy(x).cuda()


def from_tv(ten, dtype) -> np.ndarray:
    from cumm import dtypes
    from cumm import tensorview as tv
    if dtype == dtypes.bfloat16:
        bits = ten.cpu().type_view(tv.uint16).numpy()
        return (bits.astype(np.uint32) << 16).view(np.float32)
    return ten.cpu().numpy()


def rounding_eps(dtype):
    from cumm import dtypes
    if dtype == dtypes.float16:
        return 2.0**-11
    if dtype == dtypes.bfloat16:
        return 2.0**-8
    return 2.0**-24


def gen_data(rng, shape, dtype) -> np.ndarray:
    """uniform(-1, 1) values exactly representable in dtype, as a numpy
    array (float32 for bfloat16).

    On HIP, float16 subnormals are replaced by zero: the f16 MFMA
    instructions of gfx90a flush subnormal inputs to zero, which moves a
    result by more than the rounding tolerances allow."""
    from cumm import dtypes
    from cumm.constants import CUMM_HIP_BUILD
    x = rng.uniform(-1, 1, size=shape)
    if dtype == dtypes.bfloat16:
        return bf16_round(x)
    x = x.astype(dtypes.get_npdtype(dtype))
    if CUMM_HIP_BUILD and dtype == dtypes.float16:
        x[np.abs(x) < np.finfo(np.float16).tiny] = 0
    return x


def zeros_tv(shape, dtype):
    from cumm import tensorview as tv
    return tv.zeros(list(shape), dtype.tv_dtype, 0)


def rounding_atol(dtype_out, dtype_acc, k, scale) -> float:
    """absolute tolerance from the rounding of the accumulator and output.
    scale is max |reference|; a wrong kernel misses by about scale.
    """
    scale = max(1.0, scale)
    return scale * (4 * rounding_eps(dtype_acc) * np.sqrt(k) +
                    2 * rounding_eps(dtype_out))


def round_to(x: np.ndarray, dtype) -> np.ndarray:
    """values of x rounded to dtype (to nearest, ties to even), as float64."""
    from cumm import dtypes
    if dtype == dtypes.bfloat16:
        return bf16_round(x).astype(np.float64)
    return x.astype(dtypes.get_npdtype(dtype)).astype(np.float64)


def assert_rounded_output(out, ref, dtype_out, dtype_acc, k, err_msg=""):
    """an fp16/bf16 output written from an fp32 accumulator must be the
    reference rounded to nearest even. Away from rounding boundaries the
    accumulator's own error doesn't matter, so nearly every element must be
    exact and none may be more than 1 ulp away. Truncation or an
    accumulator rounded to fp16/bf16 per step fails the first condition."""
    from cumm import dtypes
    assert dtype_out in (dtypes.float16, dtypes.bfloat16)
    assert dtype_acc == dtypes.float32
    expected = round_to(ref, dtype_out)
    if dtype_out == dtypes.float16:
        ulp = np.spacing(np.abs(expected).astype(np.float16)).astype(np.float64)
    else:
        ulp = np.spacing(np.abs(expected).astype(np.float32)).astype(
            np.float64) * 2.0**16
    acc_err = 4 * rounding_eps(dtype_acc) * np.sqrt(k) * max(
        1.0, np.abs(ref).max())
    diff = np.abs(out - expected)
    worst = np.argmax(diff - ulp)
    assert np.all(diff <= ulp + acc_err), (
        f"{err_msg}: {out.flat[worst]} vs rounded reference "
        f"{expected.flat[worst]} (ref {ref.flat[worst]})")
    mismatch = np.mean(out != expected)
    assert mismatch <= 0.05, (
        f"{err_msg}: {mismatch:.1%} of the outputs differ from the reference "
        "rounded to nearest even")
