"""按 NVTX 区间和 graph replay 统计本实验 Qwen3-0.6B 的 Nsight Systems SQLite 文件。"""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sqlite3
from statistics import median

MODES = ("project","o","down","both")
# 这里按本项目每线程量化元素数识别输入宽度，不能直接套用到其他模型。
LAYER = {"quantize_8": "o", "quantize_16": "down"}
POST = ["unrolled_elementwise_kernel","elementwise_kernel",
        "elementwise_kernel","vectorized_elementwise_kernel"]


def read_replay(mode, events):
    names = [e[0] for e in events]
    graph = dict(mode=mode, kernels=len(events), kernel_sum_us=sum(e[1] for e in events)/1000)
    for mark,layer in LAYER.items():
        fused = mode in ("both",layer)
        pattern = [mark, "mma_fused"] if fused else [mark,"Kernel2",*POST]
        times = []
        for i, name in enumerate(names):
            if name == mark:
                if names[i:i+len(pattern)] != pattern:
                    raise ValueError(f"与本机采集时的内核顺序不同，请检查 {mode} {mark} 后的内核名")
                times.append(sum(e[1] for e in events[i:i+len(pattern)])/1000)
        if len(times) != 28:
            raise ValueError(f"{mode} {layer} 需要 28 行投影记录，实际 {len(times)}")
        graph[f"{layer}_us"] = sum(times)
        graph[f"{layer}_kernels"] = len(pattern)*len(times)
    return graph


def collect(path):
    groups = defaultdict(list)
    sql = """
        SELECT substr(r.text,10), k.correlationId, s.value, k.end-k.start
        FROM NVTX_EVENTS r
        JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.start >= r.start AND k.end <= r.end
        JOIN StringIds s ON s.id=k.shortName
        WHERE r.text GLOB 'decode32_*'
        ORDER BY k.start
    """
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        for mode,replay,name,elapsed in db.execute(sql):
            groups[mode,replay].append((name,elapsed))
    counts = Counter(m for m,_ in groups)
    if set(counts) != set(MODES) or len(set(counts.values())) != 1:
        raise ValueError(f"NVTX 区间或图回放缺失 {counts}")
    raw = [dict(replay_id=k, **read_replay(m,e)) for (m,k),e in groups.items()]
    summary = []
    for m in MODES:
        subset = [r for r in raw if r["mode"] == m]
        summary.append(dict(mode=m, replays=len(subset), **{
            k:median(r[k] for r in subset) for k in raw[0] if k not in ("mode","replay_id")
        }))
    return raw, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite",type=Path)
    args = parser.parse_args()
    raw,summary = collect(args.sqlite)
    for suffix,rows in [(".nodes.csv",raw),(".regions.csv",summary)]:
        with args.sqlite.with_suffix(suffix).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in summary:
        print(row)
