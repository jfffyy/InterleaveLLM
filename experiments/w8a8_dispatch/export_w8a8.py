"""将本地 Qwen3 的投影层按项目规则导出为 vLLM 可读取的 compressed-tensors。"""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nanovllm.kernels.linear_int8 import quantize_weight


PROJECTIONS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
               "mlp.gate", "mlp.up", "mlp.down")


def quantization_config():
    common = dict(num_bits=8, type="int", symmetric=True)
    group = dict(targets=["Linear"],
                 weights=dict(common, strategy="channel", dynamic=False),
                 input_activations=dict(common, strategy="token", dynamic=True))
    return dict(quant_method="compressed-tensors", format="int-quantized",
                quantization_status="compressed", config_groups={"group_0": group},
                ignore=["lm_head"])


def export(source: Path, dest: Path, device="cuda"):
    config = json.loads((source/"config.json").read_text())
    if config["model_type"] != "qwen3" or config.get("quantization_config"):
        raise ValueError("需要未量化的 Qwen3 模型")
    if dest.exists():
        raise FileExistsError(f"输出目录已存在，保留原文件 {dest}")
    targets = {f"model.layers.{i}.{p}_proj.weight"
               for i in range(config["num_hidden_layers"]) for p in PROJECTIONS}
    required = targets | {"model.embed_tokens.weight", "model.norm.weight"}
    if not config.get("tie_word_embeddings"):
        required.add("lm_head.weight")
    config["quantization_config"] = quantization_config()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"model"
        stage.mkdir()
        index = {}
        total = 0
        # 每次只将一个投影矩阵放到 GPU。保留原始分片，避免在内存中拼装整份模型。
        for shard in sorted(source.glob("model*.safetensors")):
            tensors = {}
            with safe_open(shard, framework="pt", device="cpu") as f:
                for name in f.keys():
                    if name in index:
                        raise ValueError(f"分片重复包含 {name}")
                    weight = f.get_tensor(name)
                    if name in targets:
                        q, scale = quantize_weight(weight.to(device=device, dtype=torch.bfloat16))
                        tensors[name] = q.cpu()
                        tensors[name+"_scale"] = scale.cpu()
                    else:
                        tensors[name] = weight
                save_file(tensors, stage/shard.name, metadata={"format": "pt"})
                index.update(dict.fromkeys(tensors, shard.name))
                total += sum(t.nbytes for t in tensors.values())
        if missing := required - index.keys():
            raise ValueError(f"缺少权重 {sorted(missing)[:3]}")
        if len(set(index.values())) > 1:
            (stage/"model.safetensors.index.json").write_text(json.dumps(
                dict(metadata={"total_size": total}, weight_map=index), indent=2))
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                     "generation_config.json", "LICENSE"):
            if (source/name).is_file():
                shutil.copyfile(source/name, stage/name)
        (stage/"config.json").write_text(json.dumps(config, indent=2))
        stage.rename(dest)
    print(f"{dest}  {len(targets)} 个投影矩阵，权重共 {total/2**30:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    export(args.source, args.dest, args.device)
