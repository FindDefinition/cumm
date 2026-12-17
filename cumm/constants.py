# Copyright 2024 Yan Yan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import os
import sys
from pathlib import Path
from typing import List, Optional

from ccimport import compat
import subprocess
PACKAGE_NAME = "cumm"
PACKAGE_ROOT = Path(__file__).parent.resolve()

_TENSORVIEW_INCLUDE_PATHS: List[Path] = [
    PACKAGE_ROOT.parent / "include",  # pip dev install
    PACKAGE_ROOT / "include",  # pip package
]

TENSORVIEW_INCLUDE_PATH = _TENSORVIEW_INCLUDE_PATHS[0]
if not TENSORVIEW_INCLUDE_PATH.exists():
    for p in _TENSORVIEW_INCLUDE_PATHS[1:]:
        if p.exists():
            TENSORVIEW_INCLUDE_PATH = p

assert TENSORVIEW_INCLUDE_PATH.exists()

TENSORVIEW_INCLUDE_PATH = str(TENSORVIEW_INCLUDE_PATH)
TENSORVIEW_INCLUDE_PATH = os.getenv("CUMM_INCLUDE_PATH", TENSORVIEW_INCLUDE_PATH)
TENSORVIEW_LIBCUDACXX_PATH = PACKAGE_ROOT / "libcudacxx_include"
TENSORVIEW_IS_CUDA_PREBUILT = TENSORVIEW_LIBCUDACXX_PATH.exists()
CUTLASS_MODE = False
CUTLASS_INPUT_ITER = CUTLASS_MODE and True
CUTLASS_SMEM_WARP_ITER = CUTLASS_MODE and True
CUTLASS_OUTPUT_ITER = CUTLASS_MODE and True
CUTLASS_DEBUG = False

def _find_rocm_root() -> Optional[Path]:
    candidates: List[Path] = []
    for env in ("ROCM_PATH", "HIP_PATH"):
        val = os.getenv(env, None)
        if val:
            candidates.append(Path(val))
    if importlib.util.find_spec("rocm_sdk") is not None:
        try:
            # ROCm installed from pip (rocm[devel])
            out = subprocess.check_output(
                [sys.executable, "-m", "rocm_sdk", "path", "--root"],
                stderr=subprocess.DEVNULL)
            candidates.append(Path(out.decode("utf-8").strip()))
        except Exception:
            pass
    if not compat.InWindows:
        candidates.append(Path("/opt/rocm"))
    for c in candidates:
        if (c / "include" / "hip" / "hip_runtime.h").exists():
            return c.resolve()
    return None


CUMM_CUDA_VERSION = os.getenv("CUMM_CUDA_VERSION", None)
# set CUMM_ROCM=1 to build for ROCm on a machine that also has nvcc.
_CUMM_ROCM_ENV = os.getenv("CUMM_ROCM", None)
CUMM_HIP_BUILD = False
CUMM_ROCM_PATH: Optional[Path] = None
if TENSORVIEW_IS_CUDA_PREBUILT:
    CUMM_CPU_ONLY_BUILD = False 
else:
    _has_nvcc = False
    if _CUMM_ROCM_ENV != "1":
        try:
            subprocess.check_output(["nvcc", "--version"
                                                    ]).decode("utf-8").strip()
            _has_nvcc = True
        except:
            pass
    if _has_nvcc:
        CUMM_CPU_ONLY_BUILD = False 
    else:
        if _CUMM_ROCM_ENV != "0" and not compat.InMacOS:
            CUMM_ROCM_PATH = _find_rocm_root()
        if CUMM_ROCM_PATH is not None:
            CUMM_HIP_BUILD = True
            CUMM_CPU_ONLY_BUILD = False
        else:
            CUMM_CPU_ONLY_BUILD = not compat.IsAppleSiliconMacOs
    if CUMM_CUDA_VERSION is not None:
        CUMM_CPU_ONLY_BUILD = CUMM_CUDA_VERSION.strip() == ""
        if CUMM_CPU_ONLY_BUILD:
            CUMM_HIP_BUILD = False

CUMM_DISABLE_JIT = os.getenv("CUMM_DISABLE_JIT", "0") == "1"

CUMM_MAXIMUM_NVRTC_CONV_NDIM = 3

CUMM_APPLE_METAL_CPP_ROOT = os.getenv("CUMM_APPLE_METAL_CPP_ROOT", None)