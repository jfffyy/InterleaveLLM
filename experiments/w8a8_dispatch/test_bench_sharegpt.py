"""不加载权重，检查 ShareGPT 清单、上下文边界和对照组校验。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.w8a8_dispatch.bench_sharegpt import (
    MAX_LEN, compare, digest, first_turn, sample, save, tokenizer_files, validate,
)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return ">" + messages[0]["content"]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))


def conversation(q, a):
    return dict(id="chat_0", conversations=[dict(value=q, **{"from": "human"}),
                                           dict(value=a, **{"from": "gpt"})])


class TestShareGPT(unittest.TestCase):
    def test_only_first_turn(self):
        row = conversation("X", "Y")
        row["conversations"].extend(conversation("Q", "A")["conversations"])
        self.assertEqual(first_turn(row), ("X", "Y"))
        for malformed in (None, {}, dict(row, id="chat_1"), conversation("X", "  "),
                          dict(conversations=[{"from": "gpt", "value": "X"}, None])):
            self.assertIsNone(first_turn(malformed))

    def test_deterministic_disjoint_prompts_and_reference_lengths(self):
        rows = [conversation(q, "answer") for q in "abcdefghi"]
        opts = dict(seed=26, warmup=1, requests=2, rounds=3)
        plan = sample(rows, Tokenizer(), **opts)
        self.assertEqual(plan, sample(rows, Tokenizer(), **opts))
        flat = plan["warmup"] + [r for batch in plan["batches"] for r in batch]
        self.assertEqual(len({tuple(r["prompt"]) for r in flat}), 7)
        self.assertTrue(all(len(r["prompt"]) == 2 and r["output_tokens"] == 6 for r in flat))

    def test_never_truncate_or_reuse_prompts(self):
        opts = dict(seed=1, warmup=1, requests=1, rounds=1)
        rows = [conversation("x", "a"), conversation("y", "b" * (MAX_LEN - 2))]
        sample(rows, Tokenizer(), **opts)
        for row in (conversation("x", "c"), conversation("y", "b" * (MAX_LEN - 1))):
            with self.assertRaisesRegex(ValueError, "只有 1 条"):
                sample([rows[0], row], Tokenizer(), **opts)

    def test_check_tokenizer_and_token_range(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(
                dict(model_type="qwen3", torch_dtype="bfloat16", vocab_size=256)))
            for name in ("tokenizer.json", "tokenizer_config.json"):
                (root / name).write_text("{}")
            plan = sample([conversation("x", "a"), conversation("y", "b")], Tokenizer(),
                          seed=26, warmup=1, requests=1, rounds=1)
            plan["tokenizer"] = tokenizer_files(root)
            validate(plan, root)
            plan["warmup"][0]["prompt"].append(256)
            with self.assertRaisesRegex(ValueError, "无效 token"):
                validate(plan, root)
            (root / "tokenizer.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "分词器"):
                validate(plan, root)

    def test_compare_checks_plan_not_just_totals(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "plan.json"
            path.write_text(json.dumps(dict(batches=[[dict(prompt=[1], output_tokens=2)],
                                                     [dict(prompt=[2], output_tokens=3)]])))
            for mode in ("vllm-w8a8", "w8a8"):
                (out / mode).mkdir()
                rows = [dict(mode=mode, run=i, plan_sha256=digest(path), requests=1,
                             input_tokens=1, output_tokens=i+1, duration_ms=100*i,
                             ttft_p95=10*i, itl_p95=4, e2e_p95=100*i) for i in (1, 2)]
                save(out / mode / "rounds.csv", rows)
            stats = compare(out, path, "w8a8")
            self.assertAlmostEqual(stats[0]["tok_s"], 5000 / 300)
            self.assertEqual(stats[1]["ttft_p95"], 15)
            for change in (dict(plan_sha256="different"), dict(run=2), dict(input_tokens=2)):
                save(out / "w8a8/rounds.csv", [dict(rows[0], **change), rows[1]])
                with self.assertRaisesRegex(ValueError, "不一致"):
                    compare(out, path, "w8a8")
