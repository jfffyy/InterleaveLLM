"""W8A8 选项、权重转换和只读缓存的回归测试。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from nanovllm.config import Config
from nanovllm.kernels.linear_int8 import linear_int8
from nanovllm.layers.linear import ReplicatedLinear
from nanovllm.layers.w8a8 import W8A8Backend, W8A8Linear, install_w8a8
from nanovllm.models.qwen3 import Qwen3ForCausalLM


def make_config(dtype=torch.bfloat16, model_type="qwen3", **kwargs):
    hf = SimpleNamespace(dtype=dtype, model_type=model_type, max_position_embeddings=512)
    with patch("nanovllm.config.AutoConfig.from_pretrained", return_value=hf):
        return Config(model=str(Path(__file__).parent), **kwargs)


class W8A8EngineTest(unittest.TestCase):
    def test_config(self):
        self.assertEqual(make_config().linear_backend, "auto")
        for name in ("w8a8", "w8a8_dispatch", "w8a8_v12"):
            self.assertEqual(make_config(linear_backend=name).kv_cache_dtype, "auto")
        for overrides in ({"tensor_parallel_size": 2}, {"model_type":"llama"}, {"dtype":torch.float16}):
            for name in ("w8a8_dispatch", "w8a8_v12"):
                with self.assertRaisesRegex(ValueError, "W8A8"):
                    make_config(linear_backend=name, **overrides)
        with self.assertRaisesRegex(ValueError, "linear_backend"):
            make_config(linear_backend="unsupported")

    def test_conversion_preserves_embeddings_and_head(self):
        # 只构建一个最小的 Qwen3 替身，四个投影共享一个分派器。
        model = Qwen3ForCausalLM.__new__(Qwen3ForCausalLM)
        torch.nn.Module.__init__(model)
        model.model = torch.nn.Module()
        block = torch.nn.Module()
        block.self_attn, block.mlp = torch.nn.Module(), torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([block])
        embeddings = model.model.embed_tokens = torch.nn.Embedding(10,4)
        head = model.lm_head = torch.nn.Linear(4,10,bias=False)
        head.weight = embeddings.weight
        with (patch("torch.distributed.get_world_size",return_value=1),
              patch("torch.distributed.get_rank",return_value=0)):
            for parent, name in [(block.self_attn,"qkv_proj"),(block.self_attn,"o_proj"),
                                 (block.mlp,"gate_up_proj"),(block.mlp,"down_proj")]:
                layer = ReplicatedLinear(4,8,bias=True).bfloat16()
                with torch.no_grad():
                    layer.weight.normal_()
                    layer.bias.zero_()
                setattr(parent,name,layer)
            backend = install_w8a8(model)
        self.assertIs(head.weight, embeddings.weight)
        self.assertIs(head, model.lm_head)
        self.assertIs(embeddings, model.model.embed_tokens)
        layers = [module for module in model.modules() if isinstance(module,W8A8Linear)]
        self.assertEqual(len(layers),4)
        x = torch.randn(2,4,dtype=torch.bfloat16)
        for layer in layers:
            self.assertIs(layer.backend,backend)
            self.assertEqual(layer.q_weight.dtype,torch.int8)
            self.assertEqual(layer.scale_w.shape,(8,1))
            torch.testing.assert_close(layer(x),linear_int8(x,layer.q_weight,layer.scale_w,layer.bias))
        self.assertFalse(backend.captures)
        backend.close()

    @unittest.skipUnless(torch.cuda.is_available(), "需要 GPU")
    def test_empty_cache_uses_standard_w8a8_without_compilation(self):
        with (tempfile.TemporaryDirectory() as root,
              patch("nanovllm.kernels.w8a8.cuda_fused.FusedMMA") as constructor,
              self.assertWarnsRegex(UserWarning, "W8A8")):
            backend = W8A8Backend(dispatch=True, cache_dir=root)
            self.assertIsNone(backend.route)
            constructor.assert_not_called()
            self.assertEqual(list(Path(root).iterdir()),[])
            backend.close()

    def test_v12_only_for_selected_graphs(self):
        from nanovllm.kernels.w8a8.cuda_fused import FusedMMA
        with (patch("nanovllm.kernels.w8a8.runtime.cached_shapes") as cached,
              patch("nanovllm.kernels.w8a8.cuda_fused.FusedMMA", spec=FusedMMA) as constructor):
            eager = W8A8Backend(dispatch=False, variant="v12")
            self.assertIsNone(eager.route)
            constructor.assert_not_called()
            backend = W8A8Backend(dispatch=True, variant="v12")
            cached.assert_not_called()
            constructor.assert_called_once_with("pair", variant="v12")
            self.assertEqual(backend.route.shapes, {(32, 1024, 2048), (32, 1024, 3072)})
            backend.close()
            constructor.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
