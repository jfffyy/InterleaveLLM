import unittest
from unittest.mock import patch

import torch

from nanovllm.kernels.speculative import accepted_lengths, verify_tokens


DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


class SpeculativeTest(unittest.TestCase):
    def test_greedy_correction_bonus_and_padding(self):
        # 用独热分布验证贪心结果，拒绝之后即使再次匹配也不能继续接受。
        for device in DEVICES:
            with self.subTest(device=device):
                ids = torch.tensor([[1, 2, 3, 4]] * 4, device=device)
                target = torch.tensor([[1, 2, 5, 4, 6], [1, 5, 3, 4, 6],
                                       [1, 2, 3, 4, 6], [5, 2, 3, 4, 6]], device=device)
                p = torch.nn.functional.one_hot(target, 7).float()
                q = torch.nn.functional.one_hot(ids, 7).float()
                out, counts = verify_tokens(ids, p, q)
                self.assertEqual(counts.tolist(), [2, 1, 4, 0])
                self.assertEqual(out.tolist(), [[1, 2, 5, -1, -1], [1, 5, -1, -1, -1],
                                                [1, 2, 3, 4, 6], [5, -1, -1, -1, -1]])

    def test_acceptance_threshold_and_residual(self):
        for device in DEVICES:
            ids = torch.zeros((3, 1), dtype=torch.long, device=device)
            p = torch.tensor([[[0.25, 0.75], [1., 0.]]] * 3, device=device)
            q = torch.tensor([[[0.5, 0.5]]] * 3, device=device)
            u = torch.tensor([[0.49], [0.5], [0.51]], device=device)
            out, counts = verify_tokens(ids, p, q, uniforms=u)
            self.assertEqual(counts.tolist(), [1, 0, 0])
            self.assertEqual(out.tolist(), [[0, 0], [1, -1], [1, -1]])

    def test_residual_and_bonus_weights_in_one_batch(self):
        for device in DEVICES:
            ids = torch.zeros((2, 1), dtype=torch.long, device=device)
            p = torch.tensor([[[0.125, 0.5, 0.375], [0., 0.25, 0.75]]] * 2, device=device)
            q = torch.tensor([[[0.625, 0.125, 0.25]]] * 2, device=device)
            old_p, old_q = p.clone(), q.clone()
            u = torch.tensor([[0.8], [0.1]], device=device)
            with patch("torch.multinomial", wraps=torch.multinomial) as sample:
                verify_tokens(ids, p, q, uniforms=u)
            weights = sample.call_args.args[0]
            self.assertEqual(weights.tolist(), [[0., 0.375, 0.125], [0., 0.25, 0.75]])
            torch.testing.assert_close(p, old_p)
            torch.testing.assert_close(q, old_q)

    def test_no_draft_and_empty_batch(self):
        for device in DEVICES:
            ids = torch.empty(3, 0, device=device, dtype=torch.long)
            p = torch.tensor([[[0., 1.]]] * 3, device=device)
            out, counts = verify_tokens(ids, p, p[:, :0])
            self.assertEqual(out.tolist(), [[1]] * 3)
            self.assertEqual(counts.tolist(), [0] * 3)
            out, counts = verify_tokens(ids[:0], p[:0], p[:0, :0])
            self.assertEqual(out.shape, (0, 1))
            self.assertEqual(counts.shape, (0,))

    def test_invalid_inputs(self):
        ids = torch.zeros((3, 2), dtype=torch.long)
        p = torch.ones(3, 3, 1)
        q = torch.ones(3, 2, 1)
        with self.assertRaises(ValueError):
            verify_tokens(ids, q, q)
        with self.assertRaises(ValueError):
            verify_tokens(ids, p, q, uniforms=torch.zeros(3, 1))
        with self.assertRaises(TypeError):
            verify_tokens(ids, p.half(), q)
        with self.assertRaisesRegex(ValueError, "k <= 32"):
            verify_tokens(torch.zeros(3, 33, dtype=torch.long),
                          torch.ones(3, 34, 1), torch.ones(3, 33, 1))

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    def test_all_widths_on_current_stream(self):
        # 多个 Block，最后一个 Warp 不满。覆盖不能整除 32 的 k 和最高位拒绝。
        generator = torch.Generator().manual_seed(26)
        with torch.cuda.stream(torch.cuda.Stream()):
            for k in range(1, 33):
                batch, vocab = 137, 13
                ids = torch.randint(vocab, (batch, k), generator=generator)
                p = torch.rand(batch, k + 1, vocab, generator=generator)
                q = torch.rand(batch, k, vocab, generator=generator)
                p /= p.sum(-1, keepdim=True)
                q /= q.sum(-1, keepdim=True)
                u = torch.rand(batch, k, generator=generator)
                # 第一行仅在最后一位拒绝，第二行全部接受。
                p[:2, :k] = q[:2]
                p[0, k - 1] = 0
                p[0, k - 1, (ids[0, k - 1] + 1) % vocab] = 1
                expected = accepted_lengths(ids, p, q, u)
                actual = accepted_lengths(ids.cuda(), p.cuda(), q.cuda(), u.cuda())
                self.assertEqual(actual[:2].tolist(), [k - 1, k])
                torch.testing.assert_close(actual.cpu(), expected)


if __name__ == "__main__":
    unittest.main()
