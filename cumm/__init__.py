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

from pathlib import Path

import pccm
from pccm.utils import project_is_editable, project_is_installed
import os 
import sys
from .__version__ import __version__
from .constants import CUMM_CPU_ONLY_BUILD, CUMM_DISABLE_JIT, PACKAGE_NAME
from .constants import CUMM_ROCM_BUILD_VERSION, TENSORVIEW_IS_ROCM_PREBUILT
from .constants import CUMM_HIP_BUILD, CUMM_ROCM_PATH
from cumm.constants import PACKAGE_ROOT
from ccimport import compat
from pathlib import Path 
import importlib.util 
import re
import subprocess
import warnings


def _preload_pip_rocm_runtime():
    """a ROCm wheel's core_cc has no run path to the HIP runtime; load the
    one of the pip-installed ROCm SDK if it is the ROCm version the wheel was
    built with. Local builds find theirs through a run path."""
    if importlib.util.find_spec("rocm_sdk") is None:
        return
    import rocm_sdk
    m = re.match(r"(\d+)\.(\d+)", rocm_sdk.__version__)
    sdk_version = (int(m.group(1)), int(m.group(2))) if m else None
    if CUMM_ROCM_BUILD_VERSION is not None and sdk_version != CUMM_ROCM_BUILD_VERSION:
        raise ImportError(
            "this cumm was built with ROCm {}.{}, but the installed ROCm SDK "
            "(rocm_sdk) is {}. Install the matching cumm-rocm package or "
            "ROCm SDK.".format(*CUMM_ROCM_BUILD_VERSION, rocm_sdk.__version__))
    try:
        rocm_sdk.preload_libraries("amdhip64", "hiprtc")
    except Exception as e:
        warnings.warn(f"can't preload the ROCm SDK HIP runtime: {e}")


if TENSORVIEW_IS_ROCM_PREBUILT:
    _preload_pip_rocm_runtime()

if project_is_installed(PACKAGE_NAME) and project_is_editable(
        PACKAGE_NAME) and not CUMM_DISABLE_JIT:
    from cumm.csrc.arrayref import ArrayPtr
    from cumm.tensorview_bind import TensorViewBind, AppleMetalImpl
    from cumm.common import get_hip_build_kwargs
    pccm.builder.build_pybind([ArrayPtr(), TensorViewBind(), AppleMetalImpl()],
                              PACKAGE_ROOT / "core_cc",
                              namespace_root=PACKAGE_ROOT,
                              load_library=False,
                              std="c++17" if compat.InMacOS else "c++14",
                              verbose=False,
                              **get_hip_build_kwargs())

def _determine_windows_cuda_dll_dir():
    cuda_dll_paths = []
    res_msgs = []
    # step 1: check pip installed nvidia package (e.g. nvidia-cuda-runtime-cu12)
    try:
        import nvidia 
        from nvidia import cuda_runtime
        from nvidia import cuda_nvrtc
        res = [Path(cuda_runtime.__file__).resolve().parent / "bin", Path(cuda_nvrtc.__file__).resolve().parent / "bin"]
        return res, res_msgs
    except:
        res_msgs.append("Step 1: Can't find pip nvidia cuda package, "
                "you may need to install nvidia-cuda-runtime-cu12 and "
                "nvidia-cuda-nvrtc-cu12 by pip. WARNING: "
                "use pip don't support runtime kernels because"
                "headers are missing.")

    # step 2: try to load cuda dll from torch path
    spec = importlib.util.find_spec("torch")
    if spec is not None and spec.origin is not None:
        torch_path = Path(spec.origin).parent
        libdir = torch_path / "lib"
        nvrtc_paths = list(libdir.glob("nvrtc*.dll"))
        cudart_paths = list(libdir.glob("cudart*.dll"))
        if cudart_paths and nvrtc_paths:
            cuda_dll_paths = [str(torch_path / "lib")]
            return cuda_dll_paths, res_msgs

    res_msgs.append("Step 2: Can't find pytorch cuda libraries "
            "you may need to install cuda pytorch first.")

    # step 3: check conda installed nvidia package (e.g. conda install cuda -c nvidia) 
    # use nvcc path to find cuda dll path
    # you may need to install to base env because
    # powershell don't know which env you are using
    try:
        nvcc_path = subprocess.check_output(["powershell", "-command", "(Get-Command nvcc).Source"
                                            ]).decode("utf-8").strip()
        nvcc_root = Path(nvcc_path).parent.parent
        lib = nvcc_root / "lib"
        include = nvcc_root / "include"
        if lib.exists() and include.exists():
            cuda_dll_paths = [nvcc_root / "bin"]
            return cuda_dll_paths, res_msgs
    except:
        pass
    res_msgs.append("Step 3: Can't find conda nvidia cuda package, "
            "you may need to install cuda by `conda install cuda -c nvidia` to base env.")
    # step 3: try to load cuda dll from system installed cuda path
    cuda_path = os.getenv("CUDA_PATH", None)
    if cuda_path is not None and (Path(cuda_path) / "bin").exists():
        return [Path(cuda_path) / "bin"], res_msgs

    res_msgs.append("Step 4: Can't find system cuda or system cuda version mismatch, "
            "you may need to download and install cuda")


    res_msgs.append("can't find cuda dll path, try method above.")
    return cuda_dll_paths, res_msgs

if compat.InWindows:
    if CUMM_HIP_BUILD and CUMM_ROCM_PATH is not None and (CUMM_ROCM_PATH / "bin").exists():
        # Windows has no run path: a local ROCm build loads the HIP runtime
        # and hipRTC DLLs of the ROCm it was built with
        os.add_dll_directory(str(CUMM_ROCM_PATH / "bin"))
    try:
        from cumm import core_cc
    except:
        if CUMM_HIP_BUILD:
            raise
        cuda_dll_paths, msgs = _determine_windows_cuda_dll_dir()
        if not cuda_dll_paths:
            print("\n".join(msgs), file=sys.stderr)
            raise RuntimeError("Can't find cuda libraries, install cuda first.")
        for p in cuda_dll_paths:
            os.add_dll_directory(str(p))
        try:
            from cumm import core_cc
        except:
            print("\n".join(msgs), file=sys.stderr)
            print(f"We still can't load correct cuda libs from {cuda_dll_paths}, "
                  "you need to check your installed cuda version is compatible with "
                  "installed cumm version. e.g. you must install cuda 12 "
                  "(via pip, conda or pytorch with cuda), not 11, if use"
                  "cumm-cu124, cumm-cu121 or cumm-cu126.", file=sys.stderr)
            raise 
