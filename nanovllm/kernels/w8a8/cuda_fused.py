"""在当前 PyTorch CUDA 流运行 W8A8 融合实验。默认保持 V8 的 16×32 分块。"""
from pathlib import Path
import ctypes as c
import os
import subprocess
import tempfile

import nvidia.cuda_nvrtc as nvrtc
import torch
import triton

HERE = Path(__file__).resolve().parent
NVIDIA = Path(triton.__file__).parent / "backends" / "nvidia"
# 每个版本使用 4 个 Warp。V12 每批默认准备 16 组权重，即 512 个 K 元素。
TILES = {"v8": (16, 32), "direct": (32, 16), "v12": (32, 16)}
DEFAULT_STEPS = 16


def check(status):
    if status:
        raise RuntimeError(f"CUDA 调用失败，错误码 {status}")


def compile_kernel(mode, aligned_k, variant="v8", steps=1):
    name = "mma_fused"
    # 使用当前 GPU 的架构编译。
    lib = c.CDLL(str(next((Path(nvrtc.__path__[0]) / "lib").glob("libnvrtc.so.*"))))
    major, minor = torch.cuda.get_device_capability()
    opts = (c.c_char_p * 2)(f"--gpu-architecture=sm_{major}{minor}".encode(),
                           f"--include-path={NVIDIA / 'include'}".encode())
    if (major, minor) < (8, 0):
        raise RuntimeError("本实验需要 SM80 或更新的 GPU")
    flags = {"pair": b"", "scalar": b"#define SCALAR_STORE 1\n",
             "int32": b"#define ACC_ONLY 1\n"}[mode]
    if aligned_k:
        flags += b"#define ALIGNED_K 1\n"
    if variant != "v8":
        flags += b"#define TILE_32X16 1\n"
    if variant == "v12":
        # 通用路径每次只处理 32 个 K 元素，由 pack4 为最后一组补零。
        flags += f"#define SHARED_STEPS {steps if aligned_k else 1}\n".encode()
    source = flags + (HERE / (name + ".cu")).read_bytes()
    program = c.c_void_p()
    check(lib.nvrtcCreateProgram(c.byref(program), source,
                                 (name + ".cu").encode(), 0, None, None))
    try:
        size = c.c_size_t()
        if lib.nvrtcCompileProgram(program, len(opts), opts):
            check(lib.nvrtcGetProgramLogSize(program, c.byref(size)))
            log = c.create_string_buffer(size.value)
            check(lib.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode())
        check(lib.nvrtcGetCUBINSize(program, c.byref(size)))
        binary = c.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(program, binary))
        return binary
    finally:
        check(lib.nvrtcDestroyProgram(c.byref(program)))


def show_instructions(binary, name):
    tools = NVIDIA / "bin"
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / "mma_fused.cubin"
        cubin.write_bytes(binary.raw)
        env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"])
        sas = subprocess.check_output(["cuobjdump", "-sass", str(cubin)], env=env, text=True)
        print(name, "static MMA, shared memory, barrier and store instructions:")
        for line in sas.splitlines():
            if any(op in line for op in ("IMMA", "STG.", "LDS ", "STS ", "BAR.SYNC")):
                print(line.strip().split(";")[0].strip())


class FusedMMA:
    """输入是量化后的 A、W 和两组 FP32 scale。默认返回 BF16。"""
    def __init__(self, mode="pair", inspect=False, *, variant="v8", steps=None):
        if variant not in TILES:
            raise ValueError(f"未知融合内核 {variant}，可选 {tuple(TILES)}")
        if steps is None:
            steps = DEFAULT_STEPS if variant == "v12" else 1
        elif variant != "v12" or type(steps) is not int or steps not in (1, 2, 4, 8, 16, 32):
            raise ValueError("仅 V12 支持设置 steps，可选 1、2、4、8、16、32")
        self.variant = variant
        self.tile_m, self.tile_n = TILES[variant]
        self.steps = steps
        self.device = torch.device("cuda", torch.cuda.current_device())
        torch.empty(1, device=self.device)
        self.mode = mode
        self.driver = c.CDLL("libcuda.so.1")
        self.kernels = {}
        try:
            for aligned in (False, True):
                binary = compile_kernel(mode, aligned, variant, steps)
                if inspect and aligned:
                    show_instructions(binary, f"{variant}/{mode} steps={steps}")
                mod, fn = c.c_void_p(), c.c_void_p()
                check(self.driver.cuModuleLoadData(c.byref(mod), binary))
                self.kernels[aligned] = (mod, fn)
                check(self.driver.cuModuleGetFunction(c.byref(fn), mod, b"mma_fused"))
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def close(self):
        torch.cuda.synchronize(self.device)
        for mod, _ in self.kernels.values():
            check(self.driver.cuModuleUnload(mod))
        self.kernels.clear()

    def __exit__(self, *exc):
        self.close()

    def __call__(self, a, w, sx, sw, bias=None, *, out=None):
        if not self.kernels or torch.cuda.current_device() != self.device.index:
            raise RuntimeError("请在创建内核的设备和 with 作用域内调用")
        if a.ndim != 2 or w.ndim != 2 or a.size(1) != w.size(1):
            raise ValueError("需要 A[M,K] 和 W[N,K]")
        m, k = a.shape
        n = w.size(0)
        if m > 65535 * self.tile_m or n >= 2**31 or k * 128 * 128 >= 2**31:
            raise ValueError("超出本实验网格或 INT32 安全范围")

        def validate(x, shape, dtype):
            if (x.device != self.device or x.shape != shape or x.dtype != dtype
                    or not x.is_contiguous() or x.is_neg()):
                raise ValueError(f"需要 {self.device} 的连续 {dtype} 张量，形状应为 {shape}")

        validate(a, (m,k), torch.int8)
        validate(w, (n,k), torch.int8)
        validate(sx, (m,1), torch.float32)
        validate(sw, (n,1), torch.float32)
        if bias is not None:
            if bias.device != self.device or bias.shape != (n,) or not bias.is_floating_point():
                raise ValueError("bias 应为同卡浮点向量 [N]")
            bias = bias.resolve_neg().float().contiguous()

        dtype = torch.int32 if self.mode == "int32" else torch.bfloat16
        if out is None:
            out = torch.empty((m,n), device=self.device, dtype=dtype)
        else:
            validate(out, (m,n), dtype)
            for x in (a,w,sx,sw,bias):
                if (x is not None and x.numel() and out.numel()
                        and out.data_ptr() < x.data_ptr() + x.nbytes
                        and x.data_ptr() < out.data_ptr() + out.nbytes):
                    raise ValueError("输出不能覆盖输入")
        if not m or not n:
            return out
        # K=0 时仍执行尾部计算，结果可以含偏置。
        aligned = k % (32 * self.steps) == 0 and a.data_ptr() % 4 == w.data_ptr() % 4 == 0
        _, fn = self.kernels[aligned]
        params = [c.c_void_p(x.data_ptr()) for x in (a,w,out)]
        params.extend(c.c_int(v) for v in (m,n,k))
        params.extend(c.c_void_p(x.data_ptr() if x is not None else 0) for x in (sx,sw,bias))
        args = (c.c_void_p * len(params))(*(c.addressof(v) for v in params))
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        blocks_x = (n + self.tile_n - 1) // self.tile_n
        blocks_y = (m + self.tile_m - 1) // self.tile_m
        check(self.driver.cuLaunchKernel(fn, blocks_x, blocks_y, 1,
                                         128, 1, 1, 0, stream, args, None))
        return out
