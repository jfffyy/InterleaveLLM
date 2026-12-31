"""V25 用两个独立 Python 进程验证 BF16 的冷启动、自动落盘和预捕获。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def check(model, folder, phase):
    import nanovllm
    from nanovllm import LLM, SamplingParams

    print("package", nanovllm.__file__, flush=True)
    llm = LLM(model, max_num_seqs=32, max_model_len=1024, max_num_batched_tokens=4096,
              num_kvcache_blocks=64, gpu_memory_utilization=0.72, decode_first=True,
              graph_policy="benefit", graph_history_dir=str(folder / "history"))
    reference = folder / "reference.json"
    try:
        initial = llm.graph_stats
        if phase == "cold":
            assert initial["history_shapes"] == 0
            expected = None
        else:
            assert initial["preloaded"] == [("pure", 3, 256)], initial
            expected = json.loads(reference.read_text())
        prompts = [[1]*80, [2]*80, [3]*96]
        sp = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)
        for _ in range(48 if phase == "cold" else 1):
            outputs = llm.generate(prompts, sp, use_tqdm=False)
            result = [row["token_ids"] for row in outputs]
            if expected is None:
                expected = result
                reference.write_text(json.dumps(expected))
            assert result == expected, (result, expected)
        stats = llm.graph_stats
        assert stats.get("pure_replays", 0) > 0, stats
        print(phase, stats, flush=True)
    finally:
        llm.exit()
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--phase", choices=("cold", "warm"))
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.phase:
        check(args.model, args.folder, args.phase)
    else:
        with tempfile.TemporaryDirectory() as folder:
            for phase in ("cold", "warm"):
                subprocess.run([sys.executable, "-B", __file__, "--model", args.model,
                                "--phase", phase, "--folder", folder], check=True)
