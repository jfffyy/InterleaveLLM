"""只用 Python 标准库，防止分析文件变化时把其他 CUDA 操作误计为投影。"""
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from read_nsys import POST, read_replay
from read_prefill_trace import timeline


def events(o, down):
    def projection(mark, fused):
        names = [mark, "mma_fused"] if fused else [mark,"Kernel2",*POST]
        return [(name,1000) for name in names]
    return (projection("quantize_8",o) + [("other",9000)] + projection("quantize_16",down))*28


class PrefillTimelineTest(unittest.TestCase):
    def test_only_unsubmitted_part_of_gap(self):
        # 第一处空隙 10 ns，CPU 还需 7 ns 才进入第二次启动。第三次启动已提前提交。
        stats = timeline([(10, 30, 2, 1, 7), (40, 70, 37, 2, 7), (75, 85, 60, 3, 7)])
        self.assertEqual(stats["kernel_ms"], 60 / 1e6)
        self.assertEqual(stats["gap_ms"], 15 / 1e6)
        self.assertEqual(stats["before_launch_ms"], 7 / 1e6)
        self.assertEqual(stats["launches"], 3)

    def test_one_launch_many_kernels(self):
        stats = timeline([(10, 20, 0, 1, 3), (23, 30, 0, 1, 3)])
        self.assertEqual(stats["launches"], 1)
        self.assertEqual(stats["kernels"], 2)
        self.assertEqual(stats["before_launch_ms"], 0)

    def test_reject_missing_overlapping_or_concurrent_activity(self):
        for rows in ([], [(0, 5, 0, 1, 7), (4, 8, 1, 2, 7)],
                     [(0, 5, 0, 1, 7), (6, 8, 1, 2, 8)]):
            with self.assertRaises(ValueError):
                timeline(rows)


class TraceTest(unittest.TestCase):
    def test_all_variants(self):
        for name, o, down in [("project",False,False),("o",True,False),
                              ("down",False,True),("both",True,True)]:
            row = read_replay(name,events(o,down))
            self.assertEqual(row["o_us"],56 if o else 168)
            self.assertEqual(row["down_us"],56 if down else 168)
            self.assertEqual(row["kernel_sum_us"],row["o_us"]+row["down_us"]+28*9)

    def test_incomplete_or_unexpected_trace(self):
        with self.assertRaises(ValueError):
            read_replay("project",events(True,False))
        with self.assertRaises(ValueError):
            read_replay("both",events(True,True)[1:])


if __name__ == "__main__":
    unittest.main()
