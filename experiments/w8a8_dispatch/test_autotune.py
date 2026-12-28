"""使用模拟的耗时测试磁盘缓存，无需模型或 CUDA。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nanovllm.kernels.w8a8.autotune import cache_path, load, prepare, shape_key, source_hash


class AutotuneTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = dict(gpu="5070 Ti", cuda="12.8", torch="2.8", kernel_hash="old", dtype="bf16")
        self.path = cache_path(self.root, self.profile)
        self.a, self.b = (1,4096,1024), (128,4096,1024)
        self.calls = []

    def measure(self, shapes):
        self.calls.append(shapes)
        return {s: dict(project_1=10, project_2=11, v8_1=s[0], v8_2=s[0],
                        chosen="v8" if s[0] == 1 else "project") for s in shapes}

    def run_shapes(self, *shapes, refresh=False):
        return prepare(self.root, self.profile, shapes, self.measure, refresh=refresh)

    def test_restart_and_increment(self):
        rows, new = self.run_shapes(self.a, self.a, self.b)
        self.assertEqual(new, {self.a, self.b})
        self.assertEqual(rows[self.b]["chosen"], "project")
        with patch("nanovllm.kernels.w8a8.autotune.save", side_effect=AssertionError("缓存命中不应重写")):
            self.assertEqual(self.run_shapes(self.b, self.a), (rows, set()))
        extra = {(20,n,k) for n,k in [(4096,1024),(1024,2048),(6144,1024),(1024,3072)]}
        self.assertEqual(self.run_shapes(self.a, *extra)[1], extra)
        self.assertEqual(self.calls, [{self.a,self.b},extra])
        self.assertEqual(load(self.path, self.profile)[self.b], rows[self.b])

    def test_environment_changes_are_isolated(self):
        self.run_shapes(self.a)
        for key,value in dict(gpu="A100", cuda="13", torch="2.9", kernel_hash="new", dtype="fp16").items():
            profile = {**self.profile, key: value}
            _, new = prepare(self.root, profile, [self.a], self.measure)
            self.assertEqual(new, {self.a})
            self.assertNotEqual(self.path, cache_path(self.root, profile))
        self.assertEqual(self.run_shapes(self.a)[1], set())

    def test_header_and_kernel_changes(self):
        files = {name: self.root/name for name in ("test.cu","test.h","flags.py")}
        for f in files.values():
            f.write_text("before")
        first = source_hash(files)
        for f in files.values():
            f.write_text("after")
            self.assertNotEqual(first, source_hash(files))
            f.write_text("before")
        self.assertEqual(first, source_hash(dict(reversed(list(files.items())))))

    def test_refresh_keeps_unrequested_shapes(self):
        self.run_shapes(self.a, self.b)
        self.assertEqual(self.run_shapes(self.a, refresh=True)[1], {self.a})
        self.assertEqual(self.run_shapes(self.a, self.b)[1], set())

    def test_bad_record_only_retunes_one(self):
        self.run_shapes(self.a, self.b)
        for key,value in (("chosen","bad"),("v8_2",0),("project_1",True),("project_2","10")):
            data = json.loads(self.path.read_text())
            data["results"][shape_key(self.a)][key] = value
            self.path.write_text(json.dumps(data))
            self.assertEqual(self.run_shapes(self.a,self.b)[1], {self.a})

    def test_corrupt_or_foreign_file(self):
        self.run_shapes(self.a)
        data = json.loads(self.path.read_text())
        for invalid in ("{", "[]", json.dumps(dict(data,schema=-1)),
                        json.dumps(dict(data,profile={"gpu":"A100"}))):
            self.path.write_text(invalid)
            with self.assertWarns(UserWarning):
                self.assertEqual(self.run_shapes(self.a)[1], {self.a})

    def test_failure_does_not_replace_old_cache(self):
        self.run_shapes(self.a)
        old = self.path.read_bytes()
        with self.assertRaises(ValueError):
            prepare(self.root, self.profile, [self.b], lambda _: {})
        with patch("nanovllm.kernels.w8a8.autotune.os.replace",side_effect=OSError("模拟写入失败")), self.assertRaises(OSError):
            self.run_shapes(self.b)
        self.assertEqual(old,self.path.read_bytes())
        self.assertEqual(self.run_shapes(self.b)[1], {self.b})

    def test_parallel_writers(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.run_shapes, [self.a,self.b,self.a,self.b]))
        self.assertEqual(len(self.calls),2)
        self.assertEqual(self.run_shapes(self.a,self.b)[1], set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
