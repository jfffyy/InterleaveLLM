"""一个引擎服务两条请求。A 收到首个 token 后才提交 B。"""

import argparse
import asyncio
import os
from time import perf_counter

from nanovllm import AsyncLLM, ChatPrompt, SamplingParams


async def main(path: str):
    first_a = asyncio.Event()
    finished = []

    async def read(name: str, question: str, length: int):
        prompt = ChatPrompt((("user", question),))
        params = SamplingParams(temperature=0, max_tokens=length, ignore_eos=True)
        ids = []
        if name == "B":
            await first_a.wait()
        print(f"{perf_counter() - start:6.3f}s  提交 {name}")
        async for output in engine.stream(prompt, params, request_id=name):
            assert output.request_id == name
            ids.extend(output.token_ids)
            if name == "A":
                first_a.set()
            if len(ids) in (1, 4, 8, 16, 32, 64):
                print(f"{perf_counter() - start:6.3f}s  {name} 已收到 {len(ids):2d} 个 token")
            if output.finish_reason:
                assert output.finish_reason == "length" and len(ids) == length
                finished.append(name)
        return engine.tokenizer.backend_tokenizer.decode(ids, skip_special_tokens=True)

    async with AsyncLLM(
        path, decode_first=True, max_num_seqs=4, max_num_batched_tokens=512,
        max_model_len=1024, gpu_memory_utilization=0.6,
    ) as engine:
        start = perf_counter()
        answers = await asyncio.gather(
            read("A", "用一个例子详细解释为什么要使用 KV Cache。", 64),
            read("B", "从一数到十。", 8),
        )
    print("结束顺序", " → ".join(finished))
    for name, text in zip(("A", "B"), answers):
        print(name, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    asyncio.run(main(os.path.expanduser(parser.parse_args().model_path)))
