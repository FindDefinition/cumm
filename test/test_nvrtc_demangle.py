# SPDX-License-Identifier: Apache-2.0
"""The Python decoder cufilt uses on HIP for namespace-scope variable names,
checked against llvm-cxxfilt where it is installed."""

import subprocess

import pytest

from cumm.constants import CUMM_HIP_BUILD
from cumm.nvrtc import _demangle_variable_name, _find_llvm_cxxfilt, cufilt

_VARIABLES = {
    "_Z3foo": "foo",
    "_ZN3fooE": "foo",
    "_ZN8rtc_gemm11kNumThreadsE": "rtc_gemm::kNumThreads",
    "_ZN8rtc_gemm13kSizeOfParamsE": "rtc_gemm::kSizeOfParams",
    "_ZN8rtc_gemm9kSmemSizeE": "rtc_gemm::kSmemSize",
    "_ZN8rtc_conv11kNumThreadsE": "rtc_conv::kNumThreads",
    "_ZN8rtc_conv13kSizeOfParamsE": "rtc_conv::kSizeOfParams",
    "_ZN8rtc_conv9kSmemSizeE": "rtc_conv::kSmemSize",
    "_ZN8rtc_conv22kConstantParamDataSizeE": "rtc_conv::kConstantParamDataSize",
    "_ZN12_GLOBAL__N_13fooE": "(anonymous namespace)::foo",
    "_ZN2ns12_GLOBAL__N_13barE": "ns::(anonymous namespace)::bar",
}

_UNMANGLED = ["ab3foo", "foo", "3foo", "kSizeOfParams", "Z3foo", "__Z3foo", ""]

# mangled, but not a namespace-scope variable: left to llvm-cxxfilt
_OTHER = [
    "_Z3fooi",
    "_ZL3foo",
    "_ZNSt3fooE",
    "_ZN3foo3barIiEE",
    "_ZN3foo3barEv",
    "_ZN3fooE.llvm.123",
    "_Z3foo3bar",
    "_ZN3fooxE",
    "_ZN03fooE",
    "_ZNE",
    "_Z",
]


@pytest.mark.parametrize("name", sorted(_VARIABLES))
def test_demangle_variable(name):
    assert _demangle_variable_name(name) == _VARIABLES[name]


@pytest.mark.parametrize("name", _UNMANGLED + _OTHER)
def test_demangle_variable_refuses(name):
    assert _demangle_variable_name(name) is None


@pytest.mark.skipif(not CUMM_HIP_BUILD or _find_llvm_cxxfilt() is None,
                    reason="needs a HIP build and llvm-cxxfilt")
@pytest.mark.parametrize("name", sorted(_VARIABLES) + _UNMANGLED[:-1] + _OTHER)
def test_cufilt_matches_llvm_cxxfilt(name):
    from cumm import tensorview as tv
    expected = subprocess.check_output([_find_llvm_cxxfilt(),
                                        name]).decode("utf-8").strip()
    decoded = _demangle_variable_name(name)
    if decoded is not None:
        assert decoded == expected
    # where the extension's demangler declines, the result is the decoder's
    # or llvm-cxxfilt's
    if not tv.cufilt(name):
        assert cufilt(name) == expected
