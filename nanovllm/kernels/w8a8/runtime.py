"""环境判定和只读加载入口。只在初始化时访问缓存，图回放不读文件。"""
import os
from importlib.metadata import version
from pathlib import Path
import subprocess

import torch
import triton

from .autotune import cache_path, load, source_hash
from .cuda_fused import HERE, NVIDIA
from .dispatch import GraphLinear
from nanovllm.kernels import _build

DEFAULT_CACHE = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "nanovllm" / "w8a8_dispatch"
REPEATS, ROUNDS = 12, 18
MARGIN = 0.05


def environment():
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    kernels = Path(_build.__file__).parent
    runtime, nvrtc, _ = _build._cuda_paths()
    files = {name: HERE / name for name in ("mma_fused.cu", "cuda_fused.py", "dispatch.py")}
    for name in ("linear_int8.cu", "linear_int8.py", "_build.py", "cuda_kernels.cpp"):
        files[name] = kernels / name
    for label, include in (("triton", NVIDIA / "include"), ("runtime", runtime)):
        for name in ("cuda_bf16.h", "cuda_bf16.hpp", "cuda_fp16.h", "cuda_fp16.hpp"):
            files[f"{label}/{name}"] = include / name
    files["cuda.h"] = runtime / "cuda.h"
    files["nvrtc.h"] = nvrtc / "nvrtc.h"
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        driver = "unknown"
    # 编译选项和宏定义也在 cuda_fused.py、_build.py 及 .cpp 的摘要中。
    return dict(gpu=gpu.name, arch=f"sm_{gpu.major}{gpu.minor}", sms=gpu.multi_processor_count,
                driver=driver, cuda=torch.version.cuda, torch=str(torch.__version__),
                nvrtc=version("nvidia-cuda-nvrtc-cu" + torch.version.cuda.split(".")[0]),
                triton=triton.__version__, kernel_hash=source_hash(files),
                cxx=os.environ.get("CXX", "g++"), mode="pair", dtype="bf16", bias=False,
                graph=True, rounds=ROUNDS, repeats=REPEATS, margin=MARGIN)


def cached_shapes(root=DEFAULT_CACHE):
    """只读当前 GPU 对应的表，返回选用融合算子的形状。"""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("应在 CUDA Graph 捕获前加载缓存")
    profile = environment()
    entries = load(cache_path(Path(root).expanduser(), profile), profile)
    return {shape for shape, result in entries.items() if result["chosen"] == "v8"}


def load_graph_linear(kernel, root=DEFAULT_CACHE):
    """捕获前加载一次。没有匹配的本地缓存时使用原版，推理时不触发调优。"""
    if (kernel.device.index != torch.cuda.current_device() or kernel.mode != "pair"
            or kernel.variant != "v8"):
        raise ValueError("请用当前设备的 V8 FusedMMA('pair') 加载调优结果")
    return GraphLinear(kernel, cached_shapes(root))
