"""单独验证路径选择和图回放。小矩阵使用合成的选择表，不需要下载权重。"""
import torch

from nanovllm.kernels.w8a8.cuda_fused import FusedMMA
from nanovllm.kernels.w8a8.dispatch import GraphLinear, choose_shapes, fused_linear
from nanovllm.kernels.linear_int8 import linear_int8, quantize_weight


def test_margin():
    samples = [
        dict(M=m, N=64, K=32, project_1=100, project_2=100, v8_1=a, v8_2=b)
        for m, a, b in [(1,95,95), (2,90,96), (3,96,90), (4,100,100)]
    ]
    assert choose_shapes(samples) == {(1,64,32)}
    print("PASS: 5% boundary, either pass too slow, tie")


class CountCalls:
    def __init__(self, kernel):
        self.calls = 0
        self.kernel = kernel
        self.device = kernel.device

    def __call__(self, *args):
        self.calls += 1
        return self.kernel(*args)


@torch.inference_mode()
def test_dispatch():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        from unittest import SkipTest
        raise SkipTest("需要支持 INT8 MMA 的 SM80 或更新设备")
    torch.manual_seed(93)
    with FusedMMA() as kernel, torch.cuda.stream(torch.cuda.Stream()):
        counter = CountCalls(kernel)
        route = GraphLinear(counter, {(16,64,32)})
        x = torch.randn(16,32,device="cuda",dtype=torch.bfloat16)
        weight = torch.randn(64,32,device="cuda",dtype=torch.bfloat16)
        w, sw = quantize_weight(weight)
        w2, sw2 = quantize_weight(weight[:,:16].contiguous())
        bias = torch.randn(64,device="cuda",dtype=torch.bfloat16)
        # 先预热两条可捕获路径。
        ref = linear_int8(x,w,sw)
        torch.testing.assert_close(fused_linear(kernel,x,w,sw),ref,rtol=0,atol=0)
        torch.testing.assert_close(route(x,w,sw),ref,rtol=0,atol=0)
        assert counter.calls == 0
        print("PASS: eager fallback even for a known shape")

        cases = [
            ("known shape",x,w,sw,None,1),
            ("unknown M",x[:9],w,sw,None,0),
            ("different N",x,w[:32],sw[:32],None,0),
            ("different K",x[:,:16].contiguous(),w2,sw2,None,0),
            ("bias",x,w,sw,bias,0),
            ("FP16",x.half(),w,sw,None,0),
            ("noncontiguous",x.T.contiguous().T,w,sw,None,0),
        ]
        for label,a,q,s,b,expected in cases:
            ref = linear_int8(a,q,s,b)
            before = counter.calls
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                y = route(a,q,s,b)
            assert counter.calls - before == expected
            g.replay()
            torch.testing.assert_close(y,ref,rtol=0,atol=0)
            a.copy_(torch.randn_like(a))
            if expected:
                # 16 行图只使用前 9 行，模拟将 9 个真实请求填进已有图。
                a[9:].zero_()
            g.replay()
            torch.testing.assert_close(y,linear_int8(a,q,s,b),rtol=0,atol=0)
            assert counter.calls - before == expected
            if expected:
                torch.testing.assert_close(y[:9],linear_int8(a[:9],q,s,b),rtol=0,atol=0)
            print("PASS:",label,"V8 calls during capture =",expected,"extra calls on replay = 0")
            torch.cuda.synchronize()
            del g


if __name__ == "__main__":
    test_margin()
    test_dispatch()
