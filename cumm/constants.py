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
import re
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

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


def _read_rocm_version(root: Path) -> Optional[Tuple[int, int]]:
    """ROCm (not HIP) major and minor version of a ROCm installation."""
    header = root / "include" / "rocm-core" / "rocm_version.h"
    if header.exists():
        text = header.read_text()
        major = re.search(r"#define\s+ROCM_VERSION_MAJOR\s+(\d+)", text)
        minor = re.search(r"#define\s+ROCM_VERSION_MINOR\s+(\d+)", text)
        if major and minor:
            return int(major.group(1)), int(minor.group(1))
    info = root / ".info" / "version"
    if info.exists():
        parts = info.read_text().strip().split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]), int(parts[1])
    return None


CUMM_CUDA_VERSION = os.getenv("CUMM_CUDA_VERSION", None)
# set CUMM_ROCM=1 to build for ROCm on a machine that also has nvcc.
_CUMM_ROCM_ENV = os.getenv("CUMM_ROCM", None)
# written into a ROCm wheel: the gfx targets core_cc was built for on the
# first line, the ROCm major.minor it was built with on the second.
ROCM_PREBUILT_MARKER = "rocm_prebuilt.txt"
TENSORVIEW_IS_ROCM_PREBUILT = (PACKAGE_ROOT / ROCM_PREBUILT_MARKER).exists()
CUMM_HIP_BUILD = False
CUMM_ROCM_PATH: Optional[Path] = None
# ROCm major and minor version of a HIP build
CUMM_ROCM_BUILD_VERSION: Optional[Tuple[int, int]] = None
# a HIP build uses the ROCm SDK installed from pip (rocm[devel])
CUMM_ROCM_FROM_PIP_SDK = False
# gfx targets a ROCm wheel was built for
CUMM_ROCM_PREBUILT_ARCHS: List[str] = []
if TENSORVIEW_IS_CUDA_PREBUILT:
    CUMM_CPU_ONLY_BUILD = False 
elif TENSORVIEW_IS_ROCM_PREBUILT:
    CUMM_CPU_ONLY_BUILD = False
    CUMM_HIP_BUILD = True
    CUMM_ROCM_PATH = _find_rocm_root()
    _marker_lines = (PACKAGE_ROOT / ROCM_PREBUILT_MARKER).read_text().split("\n")
    CUMM_ROCM_PREBUILT_ARCHS = _marker_lines[0].split()
    if len(_marker_lines) > 1 and re.match(r"^\d+\.\d+$", _marker_lines[1].strip()):
        _major, _minor = _marker_lines[1].strip().split(".")
        CUMM_ROCM_BUILD_VERSION = (int(_major), int(_minor))
    if (CUMM_ROCM_PATH is not None and CUMM_ROCM_BUILD_VERSION is not None
            and _read_rocm_version(CUMM_ROCM_PATH) != CUMM_ROCM_BUILD_VERSION):
        warnings.warn(
            "ignoring the ROCm installation at {}: this cumm was built with "
            "ROCm {}.{}".format(CUMM_ROCM_PATH, *CUMM_ROCM_BUILD_VERSION))
        CUMM_ROCM_PATH = None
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
            CUMM_ROCM_BUILD_VERSION = _read_rocm_version(CUMM_ROCM_PATH)
            CUMM_ROCM_FROM_PIP_SDK = CUMM_ROCM_PATH.name == "_rocm_sdk_devel"
        elif _CUMM_ROCM_ENV == "1":
            raise RuntimeError(
                "CUMM_ROCM=1 but no ROCm installation was found. Set ROCM_PATH "
                "to a ROCm root that has include/hip/hip_runtime.h, or install "
                "the ROCm SDK (rocm[devel]) in this Python environment.")
        else:
            CUMM_CPU_ONLY_BUILD = not compat.IsAppleSiliconMacOs
    if CUMM_CUDA_VERSION is not None:
        CUMM_CPU_ONLY_BUILD = CUMM_CUDA_VERSION.strip() == ""
        if CUMM_CPU_ONLY_BUILD:
            CUMM_HIP_BUILD = False

CUMM_DISABLE_JIT = os.getenv("CUMM_DISABLE_JIT", "0") == "1"

CUMM_MAXIMUM_NVRTC_CONV_NDIM = 3

CUMM_APPLE_METAL_CPP_ROOT = os.getenv("CUMM_APPLE_METAL_CPP_ROOT", None)