"""只用 Python 标准库，防止分析文件变化时把其他 CUDA 操作误计为投影。"""
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from read_nsys import POST, read_replay


def events(o, down):
    def projection(mark, fused):
        names = [mark, "mma_fused"] if fused else [mark,"Kernel2",*POST]
        return [(name,1000) for name in names]
    return (projection("quantize_8",o) + [("other",9000)] + projection("quantize_16",down))*28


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
