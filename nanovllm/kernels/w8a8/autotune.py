"""Linux/WSL 下的 W8A8 调优缓存。这里不导入 torch，缓存逻辑可以在 CPU 上测试。"""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import warnings

Shape = tuple[int, int, int]
SCHEMA = 1
TIMES = ("project_1", "v8_1", "project_2", "v8_2")


def source_hash(files: dict[str, Path]) -> str:
    """逻辑文件名保持稳定，移动实验目录不会改变源码指纹。"""
    digests = {name: hashlib.sha256(path.read_bytes()).hexdigest()
               for name, path in files.items()}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def cache_path(root: Path, profile: dict) -> Path:
    key = json.dumps([SCHEMA, profile], sort_keys=True, allow_nan=False).encode()
    return root / (hashlib.sha256(key).hexdigest() + ".json")


def shape_key(shape: Shape) -> str:
    return ",".join(map(str, shape))


def parse_shape(key):
    parts = key.split(",")
    if len(parts) == 3 and all(p.isascii() and p.isdigit() and 0 < len(p) <= 10 for p in parts):
        m, n, k = map(int, parts)
        if min(m, n, k) > 0 and key == shape_key((m,n,k)):
            return m, n, k
    return None


def valid_entry(entry):
    if not isinstance(entry, dict) or entry.get("chosen") not in ("v8", "project"):
        return False
    for field in TIMES:
        value = entry.get(field)
        if type(value) not in (int, float) or not 0 < value < math.inf:
            return False
    return True


def _valid_w8a8(_shape, entry):
    return valid_entry(entry)


def load(path, profile, *, validate=_valid_w8a8):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (ValueError, RecursionError):
        warnings.warn(f"缓存无法解析，将重新标定 {path}")
        return {}
    if (not isinstance(data, dict) or data.get("schema") != SCHEMA
            or data.get("profile") != profile or not isinstance(data.get("results"), dict)):
        warnings.warn(f"缓存格式或环境不匹配，将重新标定 {path}")
        return {}
    # 只丢弃损坏的单项，其他形状仍可复用。
    entries = {}
    for key, entry in data["results"].items():
        shape = parse_shape(key)
        if shape is not None and validate(shape, entry):
            entries[shape] = entry
    return entries


def save(path, profile, entries):
    # 同目录临时文件，写入失败也保留上一版完整 JSON。
    data = dict(schema=SCHEMA, profile=profile,
                results={shape_key(shape): value for shape, value in entries.items()})
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False, encoding="utf-8")
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def prepare(root, profile, required, benchmark, *, refresh=False, validate=_valid_w8a8):
    """只标定缺失的形状。读取和落盘时用同一个校验函数，默认校验 W8A8 耗时。"""
    path = cache_path(root, profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    required = set(required)
    # 同一环境启动多个进程时，后进入的进程在获得锁之后再读最新缓存。
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = load(path, profile, validate=validate)
        missing = required if refresh else required - entries.keys()
        if missing:
            measured = benchmark(frozenset(missing))
            if set(measured) != missing or not all(validate(k, v) for k, v in measured.items()):
                raise ValueError("调优结果不完整或耗时无效，原缓存已保留")
            entries.update(measured)
            save(path, profile, entries)
        # 缓存里有其他任务测过的形状，返回时只提取本次需要的部分。
        return {shape: entries[shape] for shape in required}, missing
