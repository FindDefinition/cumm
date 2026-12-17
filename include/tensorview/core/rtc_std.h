// SPDX-License-Identifier: Apache-2.0

// Standard library for runtime-compiled kernels. NVRTC has none, so
// nvrtc_std.h supplies the parts tensorview uses, callable from device code.
// hipRTC compiles against the host C++ standard library, where clang makes
// only constexpr functions callable from device code, and before C++20
// std::swap and tuple assignment are not constexpr. Declaring <utility>,
// <tuple> and <array> host and device gives hipRTC kernels the same parts
// at any -std. They come first so no other header has included them yet;
// <cstddef> and <new> go before them, outside the pragma, because clang's
// wrappers already add device functions to those two.
#pragma once
#if defined(__HIPCC_RTC__)
#if defined(_MSC_VER)
// The MSVC library declares std::swap in <type_traits>, which <new> includes,
// and its headers below reach C runtime functions that must stay host only.
#include <stdio.h>
#include <wchar.h>
#pragma clang force_cuda_host_device begin
#include <type_traits>
#pragma clang force_cuda_host_device end
#endif
#include <cstddef>
#include <new>
#pragma clang force_cuda_host_device begin
#include <utility>
#include <tuple>
#include <array>
#pragma clang force_cuda_host_device end
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#else
#include "nvrtc_std.h"
#endif
