import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import load_file, save_file

from experiments.w8a8_dispatch.export_w8a8 import PROJECTIONS, export
from nanovllm.kernels.linear_int8 import quantize_weight


class ExportTest(unittest.TestCase):
    def test_sharded_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"export"
            cfg = dict(model_type="qwen3", num_hidden_layers=1, tie_word_embeddings=False)
            (root/"config.json").write_text(json.dumps(cfg))
            weights = {f"model.layers.0.{p}_proj.weight": torch.randn(8, 16).bfloat16()
                       for p in PROJECTIONS}
            rest = {key: torch.randn(4, 16).bfloat16() for key in
                    ("lm_head.weight", "model.embed_tokens.weight", "model.norm.weight")}
            save_file(weights, root/"model-01.safetensors")
            save_file(rest, root/"model-02.safetensors")
            export(root, out, "cpu")
            index = json.loads((out/"model.safetensors.index.json").read_text())
            quant = json.loads((out/"config.json").read_text())["quantization_config"]
            self.assertEqual(quant["ignore"], ["lm_head"])
            self.assertEqual(len(index["weight_map"]), 17)
            layer = load_file(out/"model-01.safetensors")
            for key, w in weights.items():
                torch.testing.assert_close((layer[key], layer[key+"_scale"]), quantize_weight(w))
            torch.testing.assert_close(load_file(out/"model-02.safetensors"), rest)
            with self.assertRaises(FileExistsError):
                export(root, out, "cpu")
            self.assertEqual(json.loads((root/"config.json").read_text()), cfg)

    def test_incomplete_input_leaves_no_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"config.json").write_text('{"model_type":"qwen3","num_hidden_layers":1}')
            with self.assertRaisesRegex(ValueError, "缺少权重"):
                export(root, root/"out", "cpu")
            self.assertFalse((root/"out").exists())
