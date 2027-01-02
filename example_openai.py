"""用 OpenAI Python SDK 访问本地 InterleaveLLM。先启动 python -m uvicorn server:app。"""

import argparse

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default="请用一句话解释 KV Cache 的用途。")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--stream", action="store_true", help="逐段打印文本并读取最终用量")
    args = parser.parse_args()

    # 本地服务没有鉴权，使用占位字符串。关闭自动重试，便于观察服务返回的限流和超时。
    with OpenAI(base_url=args.base_url, api_key="local", max_retries=0) as client:
        model = client.models.list().data[0].id
        messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": args.question}]
        print("模型", model)
        if args.stream:
            usage = None
            with client.chat.completions.create(
                model=model, messages=messages, max_completion_tokens=128, temperature=0,
                stream=True, stream_options={"include_usage": True},
            ) as stream:
                for chunk in stream:
                    if chunk.choices:
                        print(chunk.choices[0].delta.content or "", end="", flush=True)
                    elif chunk.usage:
                        # 用量单独占一个分片，choices 为空。
                        usage = chunk.usage
            print()
        else:
            response = client.chat.completions.create(
                model=model, messages=messages, max_completion_tokens=128, temperature=0,
            )
            print(response.choices[0].message.content)
            usage = response.usage
        if usage:
            print(f"输入 {usage.prompt_tokens}，输出 {usage.completion_tokens}，共 {usage.total_tokens} 个 token")


if __name__ == "__main__":
    main()
