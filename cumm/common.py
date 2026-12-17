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

import collections
import ctypes
import functools
import importlib.util
import os
import re
import subprocess
from pathlib import Path
import traceback
from typing import List, Optional, Tuple

import pccm
from ccimport import compat

from cumm.constants import CUMM_APPLE_METAL_CPP_ROOT, CUMM_CPU_ONLY_BUILD, TENSORVIEW_LIBCUDACXX_PATH, TENSORVIEW_INCLUDE_PATH
from cumm.constants import CUMM_DISABLE_JIT, CUMM_HIP_BUILD, CUMM_ROCM_PATH, CUMM_ROCM_PREBUILT_ARCHS
from cumm.constants import PACKAGE_ROOT

def get_executable_path(executable: str) -> str:
    if compat.InWindows:
        cmd = ["powershell.exe", "(Get-Command {}).Path".format(executable)]
    elif compat.InLinux:
        cmd = ["which", executable]
    else:
        raise NotImplementedError
    try:
        out = subprocess.check_output(cmd)
    except subprocess.CalledProcessError:
        return ""
    return out.decode("utf-8").strip()


_GPU_NAME_TO_ARCH = {
    r"(NVIDIA )?H100": "90",
    r"(NVIDIA )?A100": "80",
    r"(NVIDIA )?RTX A[0-9]000": "86",
    r"(NVIDIA )?TESLA H100": "90",
    r"(NVIDIA )?TESLA A100": "80",
    r"(NVIDIA )?TESLA V100": "70",
    r"(NVIDIA )?TESLA P(100|4|40)": "60",
    r"(NVIDIA )?TESLA T4": "75",
    r"(NVIDIA )?QUADRO RTX A[0-9]000": "86",
    r"(NVIDIA )?QUADRO RTX [0-9]000": "75",
    r"(NVIDIA )?TITAN V": "70",
    r"(NVIDIA )?TITAN Xp": "60",
    r"(NVIDIA )?TITAN X": "52",
    r"(NVIDIA )?GeForce RTX 40[0-9]0( Ti)?": "89",
    r"(NVIDIA )?GeForce RTX 30[0-9]0( Ti)?": "86",
    r"(NVIDIA )?GeForce RTX 20[0-9]0( Ti)?": "75",
    r"(NVIDIA )?GeForce GTX 16[0-9]0( Ti)?":
    "75",  # FIXME GTX 1660 don't have Tensor Core?
    r"(NVIDIA )?GeForce GTX 10[0-9]0( Ti)?": "61",
    r"(NVIDIA )?GeForce GTX 9[0-9]0( Ti)?": "52",
}


def _get_cuda_arch_flags(is_gemm: bool = False) -> Tuple[List[str], List[Tuple[int, int]], bool]:
    r'''
    Determine CUDA arch flags to use.

    For an arch, say "6.1", the added compile flag will be
    ``-gencode=arch=compute_61,code=sm_61``.
    For an added "+PTX", an additional
    ``-gencode=arch=compute_xx,code=compute_xx`` is added.

    See select_compute_arch.cmake for corresponding named and supported arches
    when building with CMake.
    '''
    # from pytorch cpp_extension.py
    # Note: keep combined names ("arch1+arch2") above single names, otherwise
    # string replacement may not do the right thing
    named_arches = collections.OrderedDict([
        ('Maxwell', '5.2+PTX'),
        ('Pascal', '6.0;6.1+PTX'),
        ('Volta', '7.0+PTX'),
        ('Turing', '7.5+PTX'),
        ('Ampere', '8.0;8.6+PTX'),
        ('Hopper', '9.0+PTX'),
        ('Lovelace', '8.9+PTX'),
    ])

    supported_arches = [
        '3.5', '3.7', '5.0', '5.2', '6.0', '6.1', '7.0', '7.2', '7.5', '8.0',
        '8.6', '8.9', '9.0', "10.0", "12.0",
    ]
    supported_arches += ['5.3', '6.2', '7.2', '8.7']
    valid_arch_strings = supported_arches + [
        s + "+PTX" for s in supported_arches
    ]

    # The default is sm_30 for CUDA 9.x and 10.x
    # First check for an env var (same as used by the main setup.py)
    # Can be one or more architectures, e.g. "6.1" or "3.5;5.2;6.0;6.1;7.0+PTX"
    # See cmake/Modules_CUDA_fix/upstream/FindCUDA/select_compute_arch.cmake
    _arch_list = os.getenv('CUMM_CUDA_ARCH_LIST', None)
    _cuda_version = os.getenv('CUMM_CUDA_VERSION', None)
    _enable_cross_compile_aarch64 = os.getenv('CUMM_CROSS_COMPILE_TARGET',
                                              None) == "aarch64"

    if _arch_list is not None and _arch_list.lower() == "all":
        msg = ("you must provide CUDA version by CUMM_CUDA_VERSION, "
               "for example, export CUMM_CUDA_VERSION=\"10.2\"")
        assert _cuda_version is not None, msg
        cuda_ver_tuple = _cuda_version.split(".")
        if len(cuda_ver_tuple) == 2:
            major = int(cuda_ver_tuple[0])
            minor = int(cuda_ver_tuple[1])
        else:
            num = int(_cuda_version)
            major = num // 10
            minor = num % 10
        assert (major, minor) >= (10, 2), "we only support cuda >= 10.2"
        if _enable_cross_compile_aarch64:
            # 6.2: TX2, 7.2: Xavier, 8.7: Orin
            if (major, minor) < (11, 5):
                _arch_list = "5.3;6.2;7.2+PTX"
            else:
                _arch_list = "5.3;6.2;7.2;8.7+PTX"
        else:
            if is_gemm:
                if (major, minor) < (11, 0):
                    _arch_list = "3.7;5.0;5.2;6.0;6.1;7.0;7.5+PTX"
                elif (major, minor) < (11, 8):
                    _arch_list = "5.2;6.0;6.1;7.0;7.5;8.0;8.6+PTX"
                elif (major, minor) < (12, 8):
                    _arch_list = "6.0;7.0;7.5;8.0;8.6;8.9;9.0+PTX"
                else:
                    # remove sm < 70 prebuilt gemm kernels in CUDA 12.
                    # these gemm kernels will be compiled via nvrtc.
                    _arch_list = "7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"
            else:
                # flag for non-gemm kernels, they are usually simple and small.
                if (major, minor) < (11, 0):
                    _arch_list = "3.5;3.7;5.0;5.2;6.0;6.1;7.0;7.5+PTX"
                elif (major, minor) < (11, 8):
                    _arch_list = "3.5;3.7;5.0;5.2;6.0;6.1;7.0;7.5;8.0;8.6+PTX"
                elif (major, minor) < (12, 8):
                    _arch_list = "5.0;5.2;6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0+PTX"
                else:
                    _arch_list = "7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"
    _all_arch = "5.2;6.0;6.1;7.0;7.5;8.0;8.6+PTX"
    for named_arch, archval in named_arches.items():
        _all_arch = _all_arch.replace(named_arch, archval)
    _all_arch_list = _all_arch.split(';')

    # If not given, determine what's best for the GPU / CUDA version that can be found
    if not _arch_list:
        arch_list = []
        # the assumption is that the extension should run on any of the currently visible cards,
        # which could be of different types - therefore all archs for visible cards should be included
        gpu_names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name",
             "--format=csv,noheader"]).decode("utf-8")
        gpu_names = gpu_names.strip()
        gpu_names = gpu_names.split("\n")
        arch_found = True
        for i in range(len(gpu_names)):
            capability = ""
            for reg, sm in _GPU_NAME_TO_ARCH.items():
                # print(reg, gpu_names[i])
                if re.match(reg, gpu_names[i]):
                    capability = sm
            if capability == "":
                arch_list = _all_arch_list
                arch_found = False
                break
            capability_int = int(capability)
            major = capability_int // 10
            minor = capability_int % 10
            arch = f'{major}.{minor}'
            if arch not in arch_list:
                arch_list.append(arch)
        if arch_found:
            arch_list = sorted(arch_list)
            arch_list[-1] += '+PTX'
    else:
        # Deal with lists that are ' ' separated (only deal with ';' after)
        _arch_list = _arch_list.replace(' ', ';')
        # Expand named arches
        for named_arch, archval in named_arches.items():
            _arch_list = _arch_list.replace(named_arch, archval)

        arch_list = _arch_list.split(';')
    flags = []
    nums: List[Tuple[int, int]] = []
    if not arch_list:
        raise ValueError(
            "can't find arch or can't recogize your GPU. "
            "use env CUMM_CUDA_ARCH_LIST to specify your gpu arch. "
            "for example, export CUMM_CUDA_ARCH_LIST=\"8.0;8.6+PTX\"")
    have_ptx = False
    for arch in arch_list:
        if arch.endswith("+PTX"):
            arch_vers = arch.split("+")[0].split(".")
        else:
            arch_vers = arch.split(".")
        if arch not in valid_arch_strings:
            raise ValueError(
                f"Unknown CUDA arch ({arch}) or GPU not supported")
        else:
            num = arch_vers[0] + arch_vers[1]
            nums.append((int(arch_vers[0]), int(arch_vers[1])))
            if arch.endswith('+PTX'):
                have_ptx = True
                flags.append(f'-gencode=arch=compute_{num},code=[sm_{num},compute_{num}]')
            else:
                flags.append(f'-gencode=arch=compute_{num},code=sm_{num}')

                # flags.append(f'-gencode=arch=compute_{num},code=compute_{num}')

    return sorted(list(set(flags))), nums, have_ptx

def _get_nvcc_check_env():
    envs_fwd_cuda_home_and_path = {}
    if os.getenv("CUDA_HOME", None) is not None:
        envs_fwd_cuda_home_and_path["CUDA_HOME"] = os.getenv("CUDA_HOME")
    if os.getenv("PATH", None) is not None:
        envs_fwd_cuda_home_and_path["PATH"] = os.getenv("PATH")
    if not envs_fwd_cuda_home_and_path:
        return None 
    return envs_fwd_cuda_home_and_path

def get_cuda_version_by_nvcc():
    nvcc_version = subprocess.check_output(["nvcc", "--version"
                                            ],
                                            env=_get_nvcc_check_env()
                                            ).decode("utf-8").strip()
    nvcc_version_str = nvcc_version.split("\n")[3]
    version_str: str = re.findall(r"release (\d+.\d+)",
                                    nvcc_version_str)[0]
    return version_str

def get_cuda_lib_link_name_linux(lib_path: Path, lib_name: str) -> str:
    lib_name_so = f"lib{lib_name}.so"
    if (lib_path / lib_name_so).exists():
        return lib_name
    else:
        # pip installed lib may have version suffix, so we glob lib_name* and return the first one.
        libs = list(lib_path.glob(lib_name_so + "*"))
        if len(libs) == 0:
            raise ValueError(f"can't find {lib_name} in {lib_path}")
        return f":{libs[0].name}"

_CACHED_CUDA_INCLUDE_LIB: Optional[Tuple[List[Path], Path]] = None 

def _get_cuda_include_lib():
    global _CACHED_CUDA_INCLUDE_LIB
    if CUMM_HIP_BUILD:
        return _get_hip_include_lib()
    if _CACHED_CUDA_INCLUDE_LIB is None:
        if compat.InWindows:
            try:
                nvcc_path = subprocess.check_output(["powershell", "-command", "(Get-Command nvcc).Source"
                                                    ]).decode("utf-8").strip()
                lib = Path(nvcc_path).parent.parent / "lib"
                include = Path(nvcc_path).parent.parent / "include"
                if lib.exists() and include.exists():
                    if (lib / "cudart.lib").exists() and (include / "cuda.h").exists():
                        # should be nvidia conda package
                        if (include / "targets" / "x64" / "cuda").exists():
                            _CACHED_CUDA_INCLUDE_LIB = ([include, include / "targets" / "x64"], lib)
                        else:
                            _CACHED_CUDA_INCLUDE_LIB = ([include], lib)
                        return _CACHED_CUDA_INCLUDE_LIB
                    elif (lib / "x64" / "cudart.lib").exists() and (include / "cuda.h").exists():
                        _CACHED_CUDA_INCLUDE_LIB = ([include], lib / "x64")
                        return _CACHED_CUDA_INCLUDE_LIB
            except:
                pass 
            # failed to get nvcc path, use default cuda path
            nvcc_version = subprocess.check_output(["nvcc", "--version"
                                                    ]).decode("utf-8").strip()
            nvcc_version_str = nvcc_version.split("\n")[3]
            version_str: str = re.findall(r"release (\d+.\d+)",
                                        nvcc_version_str)[0]
            windows_cuda_root = Path(
                "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA")
            if not windows_cuda_root.exists():
                raise ValueError(f"can't find cuda in {windows_cuda_root}. install via cuda installer or conda first.")
            include = windows_cuda_root / f"v{version_str}\\include"
            lib64 = windows_cuda_root / f"v{version_str}\\lib\\x64"
        else:
            # check python nvidia first
            spec = importlib.util.find_spec("nvidia")

            if spec is not None and spec.submodule_search_locations is not None:
                pip_nvidia_path = Path(spec.submodule_search_locations[0])
                dirs = list(pip_nvidia_path.iterdir())
                # find cu12 or cu13
                cuda_inc_path = None 
                # this method requires nvidia-cuda-crt package, which isn't included by default in pytorch package.
                for d in dirs:
                    check_cuda_path = d / "include" / "cuda.h"
                    check_crt_path = d / "include" / "crt"
                    if d.name.startswith("cu") and d.is_dir() and check_cuda_path.exists() and check_crt_path.exists():
                        cuda_inc_path = d
                        break
                if cuda_inc_path is not None:
                    include_path = cuda_inc_path / "include"
                    lib = cuda_inc_path / "lib"
                    if include_path.exists() and lib.exists():
                        _CACHED_CUDA_INCLUDE_LIB = ([include_path], lib)
                        if (include_path / "cccl").exists():
                            _CACHED_CUDA_INCLUDE_LIB[0].append(include_path / "cccl")
                        return _CACHED_CUDA_INCLUDE_LIB

            try:
                nvcc_path = subprocess.check_output(["which", "nvcc"
                                                    ], env=_get_nvcc_check_env()).decode("utf-8").strip()
                lib = Path(nvcc_path).parent.parent / "lib64"
                include = Path(nvcc_path).parent.parent / "targets/x86_64-linux/include"

                if lib.exists() and include.exists():
                    if (lib / "libcudart.so").exists() and (include / "cuda.h").exists():
                        # should be nvidia conda package
                        _CACHED_CUDA_INCLUDE_LIB = ([include], lib)
                        if (include / "cccl").exists():
                            _CACHED_CUDA_INCLUDE_LIB[0].append(include / "cccl")
                        return _CACHED_CUDA_INCLUDE_LIB
            except:
                traceback.print_exc()
                pass 

            linux_cuda_root = Path("/usr/local/cuda")
            include = linux_cuda_root / f"include"
            lib64 = linux_cuda_root / f"lib64"
            assert linux_cuda_root.exists(), f"can't find cuda in {linux_cuda_root} install via cuda installer or conda first."
        _CACHED_CUDA_INCLUDE_LIB = ([include], lib64)
        if (include / "cccl").exists():
            _CACHED_CUDA_INCLUDE_LIB[0].append(include / "cccl")

        return _CACHED_CUDA_INCLUDE_LIB
    else:
        return _CACHED_CUDA_INCLUDE_LIB


# HIP (ROCm) build support. Kernels keep their CUDA spelling; the headers in
# tensorview/hip/shim stand in for the CUDA headers and map them to HIP.
TENSORVIEW_HIP_SHIM_PATH = str(Path(TENSORVIEW_INCLUDE_PATH) / "tensorview" / "hip" / "shim")

_HIP_ALL_ARCHS = [
    "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1102", "gfx1151",
    "gfx1200", "gfx1201", "gfx1250"
]


def hip_arch_to_cc(arch: str) -> Tuple[int, int]:
    """major/minor that HIP reports for a gfx target (gfx942 -> (9, 4)).
    Several targets share a value, so never select kernels by it.
    """
    num = arch[3:].split("-")[0]
    return (int(num[:-2]), int(num[-2], 16))


def _get_rocm_path() -> Path:
    assert CUMM_ROCM_PATH is not None, ("compiling HIP sources needs the ROCm "
        "development files (rocm[devel] or ROCM_PATH); compiling kernels at "
        "run time with hipRTC doesn't")
    return CUMM_ROCM_PATH


def _get_hip_compiler() -> str:
    exe = "amdclang++.exe" if compat.InWindows else "amdclang++"
    for d in ["lib/llvm/bin", "llvm/bin", "bin"]:
        path = _get_rocm_path() / d / exe
        if path.exists():
            return str(path)
    raise ValueError(f"can't find {exe} in {_get_rocm_path()}")


def _detect_hip_archs() -> List[str]:
    root = _get_rocm_path()
    exe_suffix = ".exe" if compat.InWindows else ""
    tools = [
        root / "lib" / "llvm" / "bin" / f"amdgpu-arch{exe_suffix}",
        root / "llvm" / "bin" / f"amdgpu-arch{exe_suffix}",
        root / "bin" / f"offload-arch{exe_suffix}",
    ]
    for tool in tools:
        if not tool.exists():
            continue
        try:
            out = subprocess.check_output([str(tool)],
                                          stderr=subprocess.DEVNULL)
        except Exception:
            continue
        archs = []
        for line in out.decode("utf-8").split():
            arch = line.strip().split(":")[0]
            if arch.startswith("gfx") and arch != "gfx000" and arch not in archs:
                archs.append(arch)
        if archs:
            return archs
    return []


def get_hip_archs() -> List[str]:
    """gfx targets to build for: CUMM_HIP_ARCH_LIST (separated by ';', ',' or
    spaces, "all" for the default release list), else the local GPUs.
    """
    arch_list = os.getenv("CUMM_HIP_ARCH_LIST", "")
    if CUMM_ROCM_PATH is None:
        # a ROCm wheel without the development files only compiles at run
        # time, for the device's own target
        return list(CUMM_ROCM_PREBUILT_ARCHS)
    if arch_list.strip().lower() == "all":
        return list(_HIP_ALL_ARCHS)
    if arch_list.strip():
        archs = re.split(r"[;, ]+", arch_list.strip())
        res = []
        for a in archs:
            a = a.strip().split(":")[0]
            if a and a not in res:
                assert re.match(r"^gfx[0-9a-f]+(-strict)?$", a), f"invalid gfx target {a}"
                res.append(a)
        return res
    archs = _detect_hip_archs()
    if not archs:
        raise ValueError(
            "can't detect AMD GPU, use env CUMM_HIP_ARCH_LIST to specify "
            "targets, for example, export CUMM_HIP_ARCH_LIST=\"gfx942\"")
    return archs


def _get_hip_device_cflags() -> List[str]:
    if CUMM_ROCM_PATH is None:
        # hipRTC takes only the macros
        return ["-D__HIP_PLATFORM_AMD__"]
    flags = ["-x", "hip", f"--rocm-path={_get_rocm_path()}", "-fno-gpu-rdc"]
    flags += [f"--offload-arch={a}" for a in get_hip_archs()]
    flags += ["-D__HIP_PLATFORM_AMD__"]
    return flags


def get_hip_build_kwargs() -> dict:
    """keyword arguments for pccm.builder.build_pybind that compile .cu
    sources with the ROCm clang. Returns {} for CUDA and CPU builds.
    """
    if not CUMM_HIP_BUILD:
        return {}
    compiler = _get_hip_compiler()
    if compat.InWindows:
        # the map splits each entry at ':', so a path with a drive letter
        # can't be in it; name the compiler and put its directory on PATH
        compiler_dir = str(Path(compiler).parent)
        paths = os.environ.get("PATH", "").split(os.pathsep)
        if not paths or os.path.normcase(paths[0]) != os.path.normcase(compiler_dir):
            os.environ["PATH"] = os.pathsep.join([compiler_dir, *paths])
        compiler = Path(compiler).stem
    cmap = os.getenv("CCIMPORT_COMPILER_LINKER_MAP", "")
    items = [x for x in cmap.split(",") if x.strip() and not x.strip().startswith("clang++:")]
    items.append(f"clang++:{compiler}")
    os.environ["CCIMPORT_COMPILER_LINKER_MAP"] = ",".join(items)
    return {
        "suffix_to_compiler": {".cu": "clang++"},
        "disable_pch": True,
    }


class _DlInfo(ctypes.Structure):
    _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
                ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p)]


def _get_dladdr():
    for lib in (None, "libdl.so.2"):
        try:
            return ctypes.CDLL(lib).dladdr
        except (OSError, TypeError, AttributeError):
            pass
    return None


def _windows_module_of_address(address: int) -> Optional[Path]:
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetModuleHandleExW.argtypes = [ctypes.c_uint32, ctypes.c_void_p,
                                            ctypes.POINTER(ctypes.c_void_p)]
    kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p,
                                            ctypes.c_uint32]
    code = (ctypes.c_ubyte * 6).from_address(address)
    if code[0] == 0xFF and code[1] == 0x25:
        # the extension's import thunk, jmp [rip+disp32]: follow it to the
        # function in the DLL
        disp = int.from_bytes(bytes(code[2:6]), "little", signed=True)
        address = ctypes.c_uint64.from_address(address + 6 + disp).value
    module = ctypes.c_void_p()
    # GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | ..._UNCHANGED_REFCOUNT
    if not kernel32.GetModuleHandleExW(0x4 | 0x2, address, ctypes.byref(module)):
        return None
    buf = ctypes.create_unicode_buffer(32768)
    if not kernel32.GetModuleFileNameW(module, buf, len(buf)):
        return None
    return Path(os.path.realpath(buf.value))


def _bound_hip_runtime() -> Tuple[List[Path], Optional[int]]:
    """the HIP runtime and hipRTC libraries cumm's extension is bound to, and
    the runtime's HIP version. The extension reports the addresses its own
    references resolved to, so dladdr (GetModuleHandleEx on Windows) names
    the copies it uses even if the process loaded another ROCm's too; where
    neither exists, the libraries are those of the pip ROCm SDK, which a ROCm
    wheel preloads."""
    from cumm.core_cc.common import CompileInfo
    version, runtime_func, hiprtc_func = CompileInfo.get_hip_runtime_info()
    libs: List[Path] = []
    dladdr = _get_dladdr()
    if dladdr is not None:
        for address in (runtime_func, hiprtc_func):
            info = _DlInfo()
            if (address and dladdr(ctypes.c_void_p(address), ctypes.byref(info))
                    and info.dli_fname):
                libs.append(Path(os.path.realpath(os.fsdecode(info.dli_fname))))
    elif compat.InWindows:
        for address in (runtime_func, hiprtc_func):
            path = _windows_module_of_address(address) if address else None
            if path is not None:
                libs.append(path)
    else:
        try:
            import rocm_sdk
            libs = list(rocm_sdk.find_libraries("amdhip64", "hiprtc"))
        except Exception:
            pass
    return libs, (version if version >= 0 else None)


def _hip_header_version(include: Path) -> Optional[int]:
    header = include / "hip" / "hip_version.h"
    if not header.exists():
        return None
    text = header.read_text()
    parts = [re.search(rf"#define\s+HIP_VERSION_{p}\s+(\d+)", text)
             for p in ("MAJOR", "MINOR", "PATCH")]
    if not all(parts):
        return None
    major, minor, patch = (int(m.group(1)) for m in parts)
    return major * 10000000 + minor * 100000 + patch


def _hip_version_str(version: int) -> str:
    return (f"{version // 10000000}.{version // 100000 % 100}."
            f"{version % 100000}")


# hipRTC predefines its release's HIP_VERSION_MAJOR/MINOR/PATCH, with no header.
# An error, unlike a warning, is still logged under -w or
# -Wno-#pragma-messages (HIPRTC_COMPILE_OPTIONS_APPEND), and it stops the
# compile before code generation; the failed compile is expected.
_HIPRTC_VERSION_SRC = (
    b"#define CUMM_STR_(x) #x\n"
    b"#define CUMM_STR(x) CUMM_STR_(x)\n"
    b"#pragma GCC error(\"cumm_hiprtc_version \" CUMM_STR(HIP_VERSION_MAJOR) \" \" "
    b"CUMM_STR(HIP_VERSION_MINOR) \" \" CUMM_STR(HIP_VERSION_PATCH))\n")


@functools.lru_cache(maxsize=None)
def _hiprtc_hip_version(hiprtc: Path) -> Optional[int]:
    """HIP version of the release of a hipRTC library, from a header-less
    compile (hiprtcVersion doesn't tell releases apart)."""
    lib = ctypes.CDLL(str(hiprtc))
    prog = ctypes.c_void_p()
    if lib.hiprtcCreateProgram(ctypes.byref(prog), _HIPRTC_VERSION_SRC,
                               b"cumm_hiprtc_version.hip", 0, None, None) != 0:
        return None
    try:
        lib.hiprtcCompileProgram(prog, 0, None)
        size = ctypes.c_size_t(0)
        lib.hiprtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value + 1)
        lib.hiprtcGetProgramLog(prog, log)
    finally:
        lib.hiprtcDestroyProgram(ctypes.byref(prog))
    m = re.search(rb"cumm_hiprtc_version (\d+) (\d+) (\d+)", log.value)
    if m is None:
        return None
    major, minor, patch = (int(g) for g in m.groups())
    return major * 10000000 + minor * 100000 + patch


def get_hiprtc_hip_include() -> Path:
    """HIP headers for hipRTC, which builds in hip_runtime.h only: those of
    the HIP runtime cumm's extension uses, found next to its libraries, else
    those of ROCM_PATH or another found ROCm root if their HIP version is the
    runtime's. Headers of another HIP version compile without an error and
    can differ in behavior, so they are refused, and so is a hipRTC library
    of another release than the runtime's.
    """
    libs, version = _bound_hip_runtime()
    if version is None:
        raise RuntimeError(
            "can't find the HIP runtime library cumm uses, so hipRTC can't be "
            "given its HIP headers")
    hiprtc = next((lib for lib in libs if "hiprtc" in lib.name), None)
    runtime = next((lib for lib in libs if "amdhip64" in lib.name), None)
    hiprtc_str = f" ({hiprtc})" if hiprtc is not None else ""
    runtime_str = f" ({runtime})" if runtime is not None else ""
    if hiprtc is not None:
        hiprtc_version = _hiprtc_hip_version(hiprtc)
        if hiprtc_version is None:
            raise RuntimeError(
                f"hipRTC{hiprtc_str} didn't report its HIP version in a test "
                "compile, so cumm can't tell whether it is from the ROCm "
                f"release of the HIP runtime cumm uses{runtime_str}")
        if hiprtc_version != version:
            raise RuntimeError(
                f"hipRTC{hiprtc_str} is from HIP "
                f"{_hip_version_str(hiprtc_version)}, but the HIP runtime "
                f"cumm uses{runtime_str} is from HIP "
                f"{_hip_version_str(version)}. hipRTC builds in its own "
                "hip_runtime.h, so it must come from the runtime's ROCm "
                "release: load that release's hipRTC library, or none, "
                "before importing cumm.")
    candidates = [lib.parent.parent / "include" for lib in libs]
    if CUMM_ROCM_PATH is not None:
        candidates.append(CUMM_ROCM_PATH / "include")
    others: List[str] = []
    for include in candidates:
        header_version = _hip_header_version(include)
        if header_version == version:
            return include
        if header_version is not None:
            others.append(f"HIP {_hip_version_str(header_version)} in {include}")
    found = f" (found only {', '.join(others)})" if others else ""
    raise RuntimeError(
        f"hipRTC{hiprtc_str} needs the HIP {_hip_version_str(version)} headers "
        f"of the HIP runtime cumm uses{runtime_str}, and none were found{found}. "
        "Install the ROCm runtime package of the same version in this "
        "Python environment (pip install \"rocm[libraries]\"), or set "
        "ROCM_PATH to a ROCm installation with HIP "
        f"{_hip_version_str(version)} headers.")


def _get_hip_include_lib() -> Tuple[List[Path], Optional[Path]]:
    if CUMM_ROCM_PATH is None:
        # a ROCm wheel without the development files compiles nothing but
        # hipRTC kernels (whose HIP headers come from the runtime, see
        # get_hiprtc_hip_include) and links nothing
        return [Path(TENSORVIEW_HIP_SHIM_PATH)], None
    root = CUMM_ROCM_PATH
    return [Path(TENSORVIEW_HIP_SHIM_PATH), root / "include"], root / "lib"


def _add_hip_kernel_flags(build_meta):
    build_meta.add_public_cflags("clang++", *_get_hip_device_cflags())
    build_meta.add_public_cflags("g++", "-D__HIP_PLATFORM_AMD__")
    build_meta.add_public_cflags("cl", "/D__HIP_PLATFORM_AMD__")


class GemmKernelFlags(pccm.Class):
    """gemm support nvrtc, so we use less flags here.
    """
    def __init__(self):
        super().__init__()
        if CUMM_HIP_BUILD:
            self.cuda_archs = [hip_arch_to_cc(a) for a in get_hip_archs()]
            self.has_ptx = False
            includes, lib64 = _get_cuda_include_lib()
            self.build_meta.add_public_includes(*includes)
            _add_hip_kernel_flags(self.build_meta)
            return
        gpu_arch_flags, self.cuda_archs, self.has_ptx = _get_cuda_arch_flags(True)
        includes, lib64 = _get_cuda_include_lib()
        self.build_meta.add_public_includes(*includes)
        self.build_meta.add_public_cflags("nvcc", *gpu_arch_flags)
        self.build_meta.add_public_cflags("nvcc",
            "-Xcudafe \"--diag_suppress=implicit_return_from_non_void_function\"",
        )

class GenericKernelFlags(pccm.Class):
    def __init__(self):
        super().__init__()
        if CUMM_HIP_BUILD:
            self.cuda_archs = [hip_arch_to_cc(a) for a in get_hip_archs()]
            self.has_ptx = False
            includes, lib64 = _get_cuda_include_lib()
            self.build_meta.add_public_includes(*includes)
            _add_hip_kernel_flags(self.build_meta)
            return
        gpu_arch_flags, self.cuda_archs, self.has_ptx = _get_cuda_arch_flags(False)
        includes, lib64 = _get_cuda_include_lib()
        self.build_meta.add_public_includes(*includes)
        self.build_meta.add_public_cflags("nvcc", *gpu_arch_flags)
        # http://www.ssl.berkeley.edu/~jimm/grizzly_docs/SSL/opt/intel/cc/9.0/lib/locale/en_US/mcpcom.msg
        self.build_meta.add_public_cflags("nvcc",
            "-Xcudafe \"--diag_suppress=implicit_return_from_non_void_function\"",
        )

class CUDALibs(pccm.Class):
    def __init__(self):
        super().__init__()
        if compat.InMacOS:
            path = Path.home() / "metal-cpp"
            if CUMM_APPLE_METAL_CPP_ROOT is not None:
                path = Path(CUMM_APPLE_METAL_CPP_ROOT)
            assert path.exists(), ("if you use mac os, you must download metal-cpp and save"
                f" it to home folder or use CUMM_APPLE_METAL_CPP_ROOT. {CUMM_APPLE_METAL_CPP_ROOT}")
            self.build_meta.add_includes(str(path))
            self.build_meta.add_ldflags("clang++", "-framework Metal", "-framework CoreGraphics")
        else:
            self.add_dependency(GenericKernelFlags)
            include, lib64 = _get_cuda_include_lib()
            if CUMM_HIP_BUILD:
                self.build_meta.libraries.extend(["amdhip64"])
                self.build_meta.libpaths.append(lib64)
                if not compat.InWindows and not CUMM_DISABLE_JIT:
                    # local builds find the ROCm runtime through a run path;
                    # wheels (CUMM_DISABLE_JIT=1) preload it in cumm/__init__.py
                    self.build_meta.add_ldflags("g++,clang++", f"-Wl,-rpath,{lib64}")
                return
            cudart_lib_name = "cudart"
            if compat.InLinux:
                cudart_lib_name = get_cuda_lib_link_name_linux(lib64, "cudart")
            self.build_meta.libraries.extend([cudart_lib_name])
            self.build_meta.libpaths.append(lib64)    

class TensorViewHeader(pccm.Class):
    def __init__(self):
        super().__init__()
        self.build_meta.add_public_includes(TENSORVIEW_INCLUDE_PATH)

class TensorViewCompileLinkFlags(pccm.Class):
    def __init__(self):
        super().__init__()
        if not CUMM_CPU_ONLY_BUILD:
            self.build_meta.add_public_cflags("nvcc,clang++,g++", "-DTV_ENABLE_HARDWARE_ACC")
            self.build_meta.add_public_cflags("cl", "/DTV_ENABLE_HARDWARE_ACC")
        self.build_meta.add_global_cflags("nvcc", "--expt-relaxed-constexpr")
        self.build_meta.add_global_cflags("cl",  "/O2")
        self.build_meta.add_global_cflags("g++,clang++", "-O3")
        if CUMM_HIP_BUILD:
            # every .cu of a build is compiled as HIP, including those of
            # classes that don't depend on the kernel flag classes.
            self.build_meta.add_global_includes(*_get_hip_include_lib()[0])
            self.build_meta.add_global_cflags("clang++", *_get_hip_device_cflags())
            if compat.InWindows:
                # ccimport adds -fPIC to every clang++ compile, which clang
                # rejects for an MSVC target. A repeated flag keeps its first
                # position, so naming it here leaves -fno-pic as the last word.
                self.build_meta.add_global_cflags("clang++", "-fPIC", "-fno-pic")
                # link with the DLL C runtime (/MD), as the cl objects do
                self.build_meta.add_global_cflags("clang++", "-fms-runtime-lib=dll")
            self.build_meta.add_global_cflags("g++", "-D__HIP_PLATFORM_AMD__")
            self.build_meta.add_global_cflags("cl", "/D__HIP_PLATFORM_AMD__")

class TensorViewImplFlags(pccm.Class):
    def __init__(self):
        super().__init__()
        self.build_meta.add_global_cflags("nvcc,clang++,g++", "-DTV_STATIC_VARIABLE_IMPLEMENTATION")
        self.build_meta.add_global_cflags("cl", "/DTV_STATIC_VARIABLE_IMPLEMENTATION")

class TensorViewCPU(pccm.Class):
    def __init__(self):
        super().__init__()
        self.build_meta.add_public_includes(TENSORVIEW_INCLUDE_PATH)
        self.add_include("array")
        self.add_include("tensorview/core/all.h")
        self.add_include("tensorview/tensor.h")
        self.add_include("tensorview/tools.h")
        self.add_include("tensorview/check.h")
        self.add_include("tensorview/profile/all.h")


class ThrustLib(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("thrust/device_vector.h")
        self.add_include("thrust/device_ptr.h")
        self.add_include("thrust/sort.h")
        self.add_include("thrust/unique.h")
        # workaround for windows CI, thrust may not exist in windows CUDA
        thrust_include = os.getenv("CUMM_THRUST_INCLUDE", "")
        if thrust_include:
            self.build_meta.add_public_includes(thrust_include)



class TensorView(pccm.Class):
    def __init__(self):
        super().__init__()
        # any project depend on TensorView will add global nvcc flags:
        if not CUMM_CPU_ONLY_BUILD:
            self.add_dependency(CUDALibs, TensorViewCPU, TensorViewCompileLinkFlags)
        else:
            self.add_dependency(TensorViewCPU, TensorViewCompileLinkFlags)

class TensorViewParallel(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorView)
        self.add_include("tensorview/parallel/all.h")
        self.build_meta.add_cflags("nvcc", "--extended-lambda")

class ExtendedLambda(pccm.Class):
    def __init__(self):
        super().__init__()
        self.build_meta.add_cflags("nvcc", "--extended-lambda")


class CummNVRTCLib(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorView)
        self.add_include("tensorview/cuda/nvrtc.h")
        self.add_include("tensorview/gemm/core/nvrtc_bases.h")

class CummNVRTCLink(pccm.Class):
    def __init__(self):
        super().__init__()
        if CUMM_HIP_BUILD:
            self.build_meta.add_libraries("hiprtc")
            return
        if compat.InLinux:
            include, lib = _get_cuda_include_lib()
            nvrtc_lib_name = get_cuda_lib_link_name_linux(lib, "nvrtc")
            nvrtc_builtins_lib_name = get_cuda_lib_link_name_linux(lib, "nvrtc-builtins")
        else:
            nvrtc_lib_name = "nvrtc"
            nvrtc_builtins_lib_name = "nvrtc-builtins"
        print(nvrtc_lib_name, nvrtc_builtins_lib_name)
        self.build_meta.add_libraries(nvrtc_lib_name)
        if compat.InLinux:
            self.build_meta.add_ldflags("g++", "-Wl,--no-as-needed", f"-l{nvrtc_builtins_lib_name}")
            self.build_meta.add_ldflags("clang++", "-Wl,--no-as-needed", f"-l{nvrtc_builtins_lib_name}")
            self.build_meta.add_ldflags("nvcc", "-Wl,--no-as-needed", f"-l{nvrtc_builtins_lib_name}")

class _CudaInclude(pccm.Class):
    def __init__(self):
        super().__init__()
        if not CUMM_CPU_ONLY_BUILD and not compat.IsAppleSiliconMacOs:
            include, lib64 = _get_cuda_include_lib()
            self.add_include("cuda.h")
            self.build_meta.add_private_includes(include)

class _HipRTCInclude(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("cstdint", "hip/hiprtc.h")

class CompileInfo(pccm.Class):
    def __init__(self):
        super().__init__()
        self.hip_archs: List[str] = []
        if CUMM_HIP_BUILD:
            self.hip_archs = get_hip_archs()
            self.cuda_archs = [hip_arch_to_cc(a) for a in self.hip_archs]
            self.gemm_cuda_archs = self.cuda_archs
            self.has_ptx = False
            self.gemm_has_ptx = False
            self.ptx_arch = (0, 0)
            self.gemm_ptx_arch = (0, 0)
        elif not CUMM_CPU_ONLY_BUILD and not compat.IsAppleSiliconMacOs:
            include, lib64 = _get_cuda_include_lib()
            _, self.cuda_archs, self.has_ptx = _get_cuda_arch_flags()
            self.ptx_arch = self.cuda_archs[-1]
            _, self.gemm_cuda_archs, self.gemm_has_ptx = _get_cuda_arch_flags(True)
            self.gemm_ptx_arch = self.gemm_cuda_archs[-1]
        else:
            self.has_ptx = False 
            self.gemm_has_ptx = False 
            self.ptx_arch = (0, 0)
            self.gemm_ptx_arch = (0, 0)
            self.cuda_archs = []
            self.gemm_cuda_archs = []
        self.add_include("vector", "tuple")
        self.add_include("string")
    
    if CUMM_CPU_ONLY_BUILD or compat.IsAppleSiliconMacOs:
        _STATIC_FUNC = pccm.static_function
    else:
        _STATIC_FUNC = pccm.cuda.static_function

    @pccm.pybind.mark
    @_STATIC_FUNC
    def get_compiled_cuda_version(self):
        code = pccm.code()
        if CUMM_CPU_ONLY_BUILD or compat.IsAppleSiliconMacOs:
            code.raw(f"return std::make_tuple(-1, -1);")
        elif CUMM_HIP_BUILD:
            # HIP runtime version, not a CUDA one; see is_hip_build.
            code.add_dependency(_CudaInclude)
            code.raw(f"return std::make_tuple(HIP_VERSION_MAJOR, HIP_VERSION_MINOR);")
        else:
            code.add_dependency(_CudaInclude)
            code.raw(f"""
            #ifdef __CUDACC_VER_MAJOR__
            return std::make_tuple(__CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
            #else
            int ver = CUDA_VERSION; // from cuda.h
            return std::make_tuple(ver / 1000, (ver % 1000) / 10);
            #endif
            """)
        return code.ret("std::tuple<int, int>")

    @pccm.pybind.mark
    @pccm.static_function
    def is_hip_build(self):
        code = pccm.code()
        code.raw(f"return {'true' if CUMM_HIP_BUILD else 'false'};")
        return code.ret("bool")

    @pccm.pybind.mark
    @pccm.static_function
    def get_hip_runtime_info(self):
        # HIP runtime version and the addresses this module's references to
        # hipRuntimeGetVersion and hiprtcCreateProgram resolved to, which
        # name the HIP runtime and hipRTC libraries it uses; (-1, 0, 0) off HIP
        code = pccm.code()
        if not CUMM_HIP_BUILD:
            code.raw(f"return std::make_tuple(-1, size_t(0), size_t(0));")
            return code.ret("std::tuple<int, size_t, size_t>")
        code.add_dependency(_CudaInclude, _HipRTCInclude)
        code.raw(f"""
        int version = -1;
        if (hipRuntimeGetVersion(&version) != hipSuccess) {{
          version = -1;
        }}
        return std::make_tuple(
            version, size_t(reinterpret_cast<std::uintptr_t>(&hipRuntimeGetVersion)),
            size_t(reinterpret_cast<std::uintptr_t>(&hiprtcCreateProgram)));
        """)
        return code.ret("std::tuple<int, size_t, size_t>")

    @pccm.pybind.mark
    @pccm.static_function
    def get_compiled_hip_arch(self):
        code = pccm.code()
        code.raw(f"""
        std::vector<std::string> res;
        """)
        for arch in self.hip_archs:
            code.raw(f"res.push_back(\"{arch}\");")
        code.raw(f"return res;")
        return code.ret("std::vector<std::string>")

    @pccm.pybind.mark
    @pccm.static_function
    def hip_arch_is_compiled(self):
        code = pccm.code()
        code.arg("arch", "std::string")
        code.raw(f"""
        auto pos = arch.find(':');
        if (pos != std::string::npos){{
            arch = arch.substr(0, pos);
        }}
        """)
        for a in self.hip_archs:
            code.raw(f"""
            if (arch == "{a}"){{
                return true;
            }}
            """)
        code.raw(f"return false;")
        return code.ret("bool")

    @pccm.pybind.mark
    @pccm.static_function
    def get_compiled_cuda_arch(self):
        code = pccm.code()
        code.raw(f"""
        std::vector<std::tuple<int, int>> res;
        """)
        for ar0, ar1 in self.cuda_archs:
            code.raw(f"res.push_back(std::make_tuple({ar0}, {ar1}));")
        code.raw(f"return res;")
        return code.ret("std::vector<std::tuple<int, int>>")

    @pccm.pybind.mark
    @pccm.static_function
    def get_compiled_gemm_cuda_arch(self):
        code = pccm.code()
        code.raw(f"""
        std::vector<std::tuple<int, int>> res;
        """)
        for ar0, ar1 in self.gemm_cuda_archs:
            code.raw(f"res.push_back(std::make_tuple({ar0}, {ar1}));")
        code.raw(f"return res;")
        return code.ret("std::vector<std::tuple<int, int>>")

    @pccm.pybind.mark
    @pccm.static_function
    def arch_is_compiled(self):
        code = pccm.code()
        code.arg("arch", "std::tuple<int, int>")
        code.raw(f"""
        """)
        for ar0, ar1 in self.cuda_archs:
            code.raw(f"""
            if (arch == std::make_tuple({ar0}, {ar1})){{
                return true;
            }}
            """)
        code.raw(f"return false;")
        return code.ret("bool")

    @pccm.pybind.mark
    @pccm.static_function
    def arch_is_compiled_gemm(self):
        code = pccm.code()
        code.arg("arch", "std::tuple<int, int>")
        code.raw(f"""
        """)
        for ar0, ar1 in self.gemm_cuda_archs:
            code.raw(f"""
            if (arch == std::make_tuple({ar0}, {ar1})){{
                return true;
            }}
            """)
        code.raw(f"return false;")
        return code.ret("bool")

    @pccm.pybind.mark
    @pccm.static_function
    def arch_is_compatible(self):
        code = pccm.code()
        code.arg("arch", "std::tuple<int, int>")
        if self.has_ptx:
            code.raw(f"""
            if (arch > std::make_tuple({self.ptx_arch[0]}, {self.ptx_arch[1]})){{
                return true;
            }}
            """)
        code.raw(f"""
        return arch_is_compiled(arch);
        """)
        return code.ret("bool")

    @pccm.pybind.mark
    @pccm.static_function
    def arch_is_compatible_gemm(self):
        code = pccm.code()
        code.arg("arch", "std::tuple<int, int>")
        if self.gemm_has_ptx:
            code.raw(f"""
            if (arch > std::make_tuple({self.gemm_ptx_arch[0]}, {self.gemm_ptx_arch[1]})){{
                return true;
            }}
            """)
        code.raw(f"""
        return arch_is_compiled_gemm(arch);
        """)
        return code.ret("bool")

    @pccm.pybind.mark
    @pccm.static_function
    def algo_can_use_ptx(self):
        code = pccm.code()
        code.arg("min_arch", "std::tuple<int, int>")
        code.arg("arch", "std::tuple<int, int>")
        ptx_arch = self.ptx_arch
        if self.has_ptx:
            code.raw(f"""
            auto ptx_arch = std::make_tuple({ptx_arch[0]}, {ptx_arch[1]});
            return min_arch <= ptx_arch && arch >= ptx_arch;
            """)
        code.raw(f"return false;")
        return code.ret("bool")

    @pccm.pybind.mark
    @pccm.static_function
    def gemm_algo_can_use_ptx(self):
        code = pccm.code()
        code.arg("min_arch", "std::tuple<int, int>")
        code.arg("arch", "std::tuple<int, int>")

        ptx_arch = self.gemm_ptx_arch
        if self.gemm_has_ptx:
            code.raw(f"""
            auto ptx_arch = std::make_tuple({ptx_arch[0]}, {ptx_arch[1]});
            return min_arch <= ptx_arch && arch >= ptx_arch;
            """)
        code.raw(f"return false;")
        return code.ret("bool")

    @pccm.pybind.mark
    @pccm.static_function
    def algo_can_be_nvrtc_compiled(self):
        code = pccm.code()
        code.arg("min_arch", "std::tuple<int, int>")
        cuda_ver_to_max_arch = [
            ((12, 8), (10, 0)),
            ((11, 8), (9, 0)),
            ((11, 1), (8, 6)),
            ((11, 0), (8, 0)),
            ((10, 2), (7, 5)),
        ]
        if CUMM_HIP_BUILD:
            # hipRTC compiles every kernel family generated for HIP.
            code.raw(f"return true;")
            return code.ret("bool")
        code.raw(f"""
        auto cuda_ver = get_compiled_cuda_version();
        """)
        for ver, max_arch in cuda_ver_to_max_arch:
            code.raw(f"""
            if (cuda_ver >= std::make_tuple({ver[0]}, {ver[1]})){{
                return min_arch <= std::make_tuple({max_arch[0]}, {max_arch[1]});
            }}
            """)
        code.raw(f"""
        return false;
        """)
        return code.ret("bool")

class TensorViewKernel(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/cuda/kernel_all.h")
        self.add_include("tensorview/cuda/device_ops.h")
        self.add_include("tensorview/gemm/debug.h")

def get_cuda_version():
    try:
        nvcc_output = subprocess.check_output(["nvcc", "--version"]).decode("utf-8")
        version_match = re.search(r"release (\d+\.\d+)", nvcc_output)
        if version_match:
            return version_match.group(1)
        else:
            raise ValueError("CUDA version not found in nvcc output")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to run nvcc: {e}")

def _locate_cudart_includes_for_nvrtc():
    try:
        from nvidia import cuda_runtime
        res = [Path(cuda_runtime.__file__).resolve().parent / "include"]
        return res
    except:
        pass
    # try to use include files in triton, assume you install cumm with
    # lower version than pytorch (triton)
    try:
        import triton 
        triton_path = Path(triton.__file__).resolve().parent
        inc_path = triton_path / "backends" / "nvidia" / "include"
        if inc_path.exists() and (inc_path / "cuda_fp16.h").exists():
            return [inc_path]
    except:
        pass
    try:
        from cumm.core_cc.common import CompileInfo
        cuda_ver_compiled = CompileInfo.get_compiled_cuda_version()
        includes, _ = _get_cuda_include_lib()
        cuda_ver = get_cuda_version()
        cuda_ver_ints = tuple(map(int, cuda_ver.split(".")))[:2]
        assert cuda_ver_ints >= cuda_ver_compiled, f"cuda version {cuda_ver} is less than compiled version {cuda_ver_compiled}"
        return includes
    except:
        pass 

    raise ValueError("can't find cudart include for nvrtc, you must either install cuda to your system "
        "or use nvidia pip package (nvidia-cuda-runtime-cu12) (see https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/).")

class TensorViewNVRTC(pccm.Class):
    """a class that contains all tensorview features with nvrtc support.
    """
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/core/all.h")
        self.add_include("tensorview/core/arrayops/linalg.h")
        self.add_include("tensorview/parallel/ops.h")

        if compat.InMacOS:
            self.build_meta.add_public_includes(TENSORVIEW_INCLUDE_PATH)
        else:
            if not CUMM_CPU_ONLY_BUILD:
                # here we can't depend on GemmKernelFlags
                # because nvrtc don't support regular arch flags.
                if CUMM_HIP_BUILD:
                    includes, lib64 = _get_cuda_include_lib()
                elif TENSORVIEW_LIBCUDACXX_PATH.exists():
                    includes = [str(TENSORVIEW_LIBCUDACXX_PATH)]
                    includes += _locate_cudart_includes_for_nvrtc()
                else:
                    includes, lib64 = _get_cuda_include_lib()
                self.build_meta.add_public_includes(*includes, TENSORVIEW_INCLUDE_PATH)

                self.add_include("tensorview/cuda/kernel_utils.h")
                self.build_meta.add_public_cflags("nvcc", "-DTV_ENABLE_HARDWARE_ACC")
                if CUMM_HIP_BUILD:
                    self.build_meta.add_public_cflags("clang++", "-DTV_ENABLE_HARDWARE_ACC")
            self.add_include("tensorview/tensorview.h")

            # if compat.InLinux:
            #     nvrtc_include = PACKAGE_ROOT / "nvrtc_include"
            #     self.build_meta.add_public_includes(nvrtc_include)

class TensorViewViewClass(pccm.Class):
    """a class that contains tensorview/tensorview.h.
    """
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/tensorview.h")

class TensorViewCore(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorViewHeader)
        self.add_include("tensorview/core/all.h")
        self.add_include("tensorview/core/arrayops/simple.h")


class TensorViewArrayLinalg(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorViewCore)
        self.add_include("tensorview/core/arrayops/linalg.h")
        self.add_include("tensorview/geometry/all.h")

class EigenLib(pccm.Class):
    def __init__(self):
        super().__init__()
        eigen_include = "/usr/include/eigen3/"
        self.build_meta.add_public_includes(eigen_include)
        self.add_include("Eigen/Core")
        self.add_include("Eigen/Dense")
        self.add_include("Eigen/Geometry")
        self.add_include("Eigen/StdVector")

class TensorViewNVRTCKernel(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorViewNVRTC)
        self.add_include("tensorview/cuda/device_ops.h")
        self.add_include("tensorview/gemm/debug.h")


class TensorViewHashKernel(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorViewKernel)
        self.add_include("tensorview/hash/all.cu.h")

class TensorViewNVRTCHashKernel(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorViewNVRTC)
        self.add_include("tensorview/hash/linear.cu.h")

class TensorViewMath(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/math/all.h")


class GemmDTypes(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/gemm/dtypes/all.h")


class GemmBasic(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/core/nvrtc/runtime_include.h"
                         )  # for __global__, __host__ and other cuda attrs.
        self.add_include("tensorview/gemm/core/constants.h")
        self.add_include("tensorview/gemm/core/utils.h")
        self.add_include("tensorview/gemm/core/nvrtc_params.h")
        self.add_include("tensorview/gemm/dtypes/all.h")

class GemmBasicHost(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/gemm/core/params.h")
        self.add_include("tensorview/gemm/core/nvrtc_bases.h")

class GemmBasicKernel(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(GemmBasic)
        self.add_include("tensorview/gemm/arch/memory.h")
        self.add_include("tensorview/gemm/arch/transpose.h")
        self.add_include("tensorview/gemm/arch/semaphore.h")


class PyBind11(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("pybind11/stl.h")
        self.add_include("pybind11/pybind11.h")
        self.add_include("pybind11/numpy.h")
        # self.add_include("pybind11/eigen.h")
        self.add_include("pybind11/stl_bind.h")

        if compat.InMacOS:
            self.build_meta.add_ldflags("clang++", "-Wl,-undefined,dynamic_lookup")

class BoostGeometryLib(pccm.Class):
    def __init__(self):
        super().__init__()
        boost_root = os.getenv("BOOST_ROOT", None)
        assert boost_root is not None, f"can't find BOOST_ROOT env"
        boost_root_p = Path(boost_root)
        assert (boost_root_p / "boost" / "geometry").exists()
        self.add_include("boost/geometry.hpp")


class NlohmannJson(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/thirdparty/nlohmann/json.hpp")


class TslRobinMap(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/thirdparty/tsl/robin_map.h")

class CppTimer(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_include("tensorview/profile/cuda_profiler.h")
        self.build_meta.add_public_cflags("g++,clang++,nvcc", "-DTV_USE_LIBRT")
        self.build_meta.add_libraries("rt")

class TensorViewCPULLVM(pccm.Class):
    def __init__(self):
        super().__init__()
        self.build_meta.add_public_includes(TENSORVIEW_INCLUDE_PATH)
        self.add_include("array")

        self.add_include("tensorview/core/all.h")
        self.add_include("tensorview/tensor.h")
        self.add_include("tensorview/check.h")
        self.add_include("tensorview/profile/all.h")
        # self.build_meta.add_global_cflags("g++,clang++", "-g")
        # currently llvmlite can't handle iostream, so
        # we must disable it by -DTV_LLVM_JIT for tensorview library
        self.build_meta.add_global_cflags("g++,clang++", "-DTV_LLVM_JIT")

class TensorViewLLVM(pccm.Class):
    def __init__(self):
        super().__init__()
        self.build_meta.add_global_cflags("nvcc", "--expt-relaxed-constexpr")
        self.build_meta.add_global_cflags("cl",  "/O2")
        self.build_meta.add_global_cflags("g++,clang++", "-O3")

        if not CUMM_CPU_ONLY_BUILD:
            self.add_dependency(CUDALibs, TensorViewCPULLVM)
            self.build_meta.add_public_cflags("nvcc,clang++,g++", "-DTV_ENABLE_HARDWARE_ACC")
            self.build_meta.add_public_cflags("cl", "/DTV_ENABLE_HARDWARE_ACC")
        else:
            self.add_dependency(TensorViewCPULLVM)

class TensorViewNVRTCDev(pccm.Class):
    def __init__(self):
        super().__init__()
        self.add_dependency(TensorViewNVRTC)

    @pccm.cuda.static_function(device=True)
    def device_function(self):
        code = pccm.code()
        code.arg("a, b", "float")
        code.raw("return a + b;")
        return code.ret("float")